import argparse
import asyncio
import datetime
import glob
import json
import logging
import os
import sys
import threading
import time

import cv2
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app_config import (BORDER_THICKNESS, CONF_THRESHOLD, FONT_SCALE,
                        FONT_THICKNESS, FRONTEND_URL, RUNNING_PORT,
                        VOTE_THRESHOLD, camera, classified_labels, clients,
                        current_truck_id, event_queue, frame_queue, lock,
                        main_loop, model, result_queue, track_history)
from helpers.fps_counter import fps_counter
from helpers.scheduler import start_scheduler
from services.hikrobot_camera import HikrobotCamera
from services.save_detection_result import async_handle_detection_result


class TruckRequest(BaseModel):
    truck_id: str

# ===================== INIT =====================
logging.getLogger("ultralytics").setLevel(logging.WARNING)

for folder in ["captures", os.path.join("captures", "results"), os.path.join("captures", "errors")]:
    os.makedirs(folder, exist_ok=True)

video_path = r"/home/abel-linux/Desktop/Works/Delta-Anugrah/Sawit/sawit/video.avi"

def get_camera(video_path=video_path):
    global camera
    if camera is None:
        if video_path:
            camera = cv2.VideoCapture(video_path)
        else:
            from services.hikrobot_camera import HikrobotCamera
            camera = HikrobotCamera()
            camera.connect()
    return camera

def draw_roi(frame):
    return frame

def draw_boxes(frame, results, label_override=None):
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        label = label_override or results.names[cls_id]
        score = float(box.conf[0])

        track_id = int(box.id[0]) if box.id is not None else None
        if track_id in classified_labels:
            label, score = classified_labels[track_id]

        color = (0, 0, 255) if "rej" in label.lower() else (0, 255, 0)
        text = f"ID: {track_id} -{label} ({score:.2f})"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BORDER_THICKNESS)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
        cv2.rectangle(frame, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
        cv2.putText(
            frame,
            text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            (255, 255, 255),
            FONT_THICKNESS,
        )
    return frame

def capture_frames(video_path=video_path):
    print(f"🎥 Opening video: {os.path.abspath(video_path)}")
    cam = get_camera(video_path)
    if not cam.isOpened():
        print("❌ Gagal open video file!")
        return
    while True:
        if isinstance(cam, cv2.VideoCapture):  # 📼 kalau source dari video file
            ret, frame = cam.read()
            if not ret:
                print("📼 Video habis atau gagal dibaca.")
                break
            frame = cv2.resize(frame, (640, 480))
        else:  # 🎥 kalau Hikrobot camera
            with lock:
                frame = cam.grab_frame()
        
        # if frame is None:
        #     continue
        # if not frame_queue.full():
        #     frame_queue.put(frame)
        time.sleep(0.001)

def detect_and_classify():
    """Deteksi + tracking + voting dengan conditional trunk detection"""
    print("🚀 DETECT AND CLASSIFY STARTED")
    cv2.namedWindow("Camera/Video", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Camera/Video", 640, 480)

    cam = get_camera(video_path)
    processed_objects = set()
    inactive_counter = {}

    while True:
        ret, frame = cam.read()
        if not ret:
            print("📼 Video habis atau gagal dibaca.")
            break

        frame = cv2.resize(frame, (640, 480))

        # FPS counter
        fps = fps_counter()

        # 🔹 Step 1: YOLO tracking
        results = model.track(frame, persist=True, conf=CONF_THRESHOLD, tracker="bytetrack.yaml")[0]


        # Active track list
        current_active_tracks = set()

        # 🔹 Gambar garis referensi
        height, width, _ = frame.shape
        center_x = width // 2
        offset = 500
        line_thickness = 7
        line_right = center_x + offset - 100
        line_left = center_x - offset - 650
        y_top, y_bottom = 0, height
        detection_start_x = width - 2200

        # cv2.line(frame, (line_left, y_top), (line_left, y_bottom), (0, 255, 0), line_thickness)
        # cv2.line(frame, (line_right, y_top), (line_right, y_bottom), (0, 255, 0), line_thickness)
        # cv2.line(frame, (detection_start_x, y_top), (detection_start_x, y_bottom), (255, 0, 0), line_thickness)
        # cv2.line(frame, (line_left + 700, y_top), (line_left + 700, y_bottom), (0, 0, 255), line_thickness)

        annotated_frame = draw_boxes(frame.copy(), results)
        cv2.line(annotated_frame, (line_left, y_top), (line_left, y_bottom), (0, 255, 0), line_thickness)
        cv2.line(annotated_frame, (line_right, y_top), (line_right, y_bottom), (0, 255, 0), line_thickness)
        cv2.line(annotated_frame, (detection_start_x, y_top), (detection_start_x, y_bottom), (255, 0, 0), line_thickness)
        cv2.line(annotated_frame, (line_left + 700, y_top), (line_left + 700, y_bottom), (0, 0, 255), line_thickness)

        cv2.imshow("Camera/Video", annotated_frame)
        cv2.waitKey(1)

        # 🔹 Step 2: Loop hasil detection
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                track_id = int(box.id[0].cpu().numpy()) if box.id is not None else -1
                label = results.names[cls_id]
                score = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                print(f"Class={cls_id}, Label={label}, Confidence={score:.2f}, TrackID={track_id}")
                if track_id == -1:
                    continue

                current_active_tracks.add(track_id)

                # ⛔ Skip kalau udah diproses final
                if track_id in processed_objects:
                    continue

                # ⛔ Skip kalau udah kelewat kiri (buah kepotong)
                if x1 < (line_left + 100):
                    if track_id in track_history and track_history[track_id].get("processed", False):
                        processed_objects.add(track_id)
                    continue

                # ⛔ Skip kalau belum masuk area detection (kanan biru)
                if x1 > detection_start_x:
                    continue

                # Reset inactive counter
                inactive_counter.pop(track_id, None)

                # 🆕 Track baru
                if track_id not in track_history:
                    track_history[track_id] = {
                        "votes": 1,
                        "label": label,
                        "score": score,
                        "processed": False,
                        "saved": False,
                        "first_detection_x": x1,
                        # Multi-class slot
                        "ripeness_status": None,
                        "ripeness_confidence": 0,
                        "tp_status": None,
                        "tp_confidence": 0,
                    }
                else:
                    # ✅ Update voting
                    if track_history[track_id]["label"] == label:
                        track_history[track_id]["votes"] += 1
                        if score > track_history[track_id]["score"]:
                            track_history[track_id]["score"] = score
                    else:
                        current_x = x1
                        first_x = track_history[track_id].get("first_detection_x", current_x)
                        if (score > (track_history[track_id]["score"] + 0.3) and abs(current_x - first_x) < 100):
                            track_history[track_id].update({
                                "label": label,
                                "votes": 1,
                                "score": score,
                                "processed": False,
                                "saved": False
                            })
                        else:
                            track_history[track_id]["votes"] += 1

                # 🔹 Finalization logic
                if (track_history[track_id]["votes"] >= VOTE_THRESHOLD
                        and not track_history[track_id]["processed"]
                        and track_id not in processed_objects):
                    print(f'SAVED')

                    final_label = track_history[track_id]["label"]
                    final_score = track_history[track_id]["score"]

                    print(f"✅ FINAL Label={final_label}, Score={final_score:.2f}")

                    if final_label.lower() in ["acc", "rej"]:
                        track_history[track_id]["ripeness_status"] = final_label
                        track_history[track_id]["ripeness_confidence"] = final_score
                    elif final_label.lower() == "tp":
                        track_history[track_id]["tp_status"] = final_label
                        track_history[track_id]["tp_confidence"] = final_score

                    # Mark processed
                    track_history[track_id]["processed"] = True
                    track_history[track_id]["saved"] = True
                    processed_objects.add(track_id)

                    ripeness_status = track_history[track_id]["ripeness_status"]
                    ripeness_confidence = track_history[track_id]["ripeness_confidence"]
                    tp_status = track_history[track_id]["tp_status"]
                    tp_confidence = track_history[track_id]["tp_confidence"]

                    if ripeness_status and ripeness_confidence and x1 < (line_left + 100):
                        annotated_frame = frame.copy()
                        annotated_frame = draw_boxes(annotated_frame, results)
                        annotated_frame = draw_roi(annotated_frame)

                        print(f"💾 SAVE: ripeness={ripeness_status}, tp={tp_status}")
                        async_handle_detection_result(
                            annotated_frame,
                            final_label,
                            ripeness_confidence,
                            ripeness_status,
                            {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2},
                            tp_status,
                            tp_confidence
                        )
                else :
                    print(f'NOT SAVED')

        # 🔹 Cleanup inactive tracks
        inactive_tracks = set(track_history.keys()) - current_active_tracks
        for track_id in inactive_tracks:
            inactive_counter[track_id] = inactive_counter.get(track_id, 0) + 1
            if inactive_counter[track_id] >= 10:
                track_history.pop(track_id, None)
                classified_labels.pop(track_id, None)
                processed_objects.discard(track_id)
                inactive_counter.pop(track_id, None)

        # 🔹 Streaming
        stream_frame = draw_roi(draw_boxes(frame.copy(), results))
        _, buffer = cv2.imencode(".jpg", stream_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        if result_queue.full():
            try:
                result_queue.get_nowait()
            except:
                pass
        result_queue.put(buffer.tobytes())

def generate_frames():
    """Fixed generator untuk streaming"""
    while True:
        try:
            if not result_queue.empty():
                frame_bytes = result_queue.get()
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + 
                       frame_bytes + 
                       b"\r\n")
            else:
                # ✅ Yield empty frame kalo queue kosong
                time.sleep(0.01)  # Reduced sleep time
                continue
        except Exception as e:
            print(f"❌ Error in generate_frames: {e}")
            break

# =============== PARSER ===============
parser = argparse.ArgumentParser()
parser.add_argument("--api", action="store_true")
parser.add_argument("--video", type=str, help="Path to video file")
args = parser.parse_args()
# =====================================

# ===================== FASTAPI =====================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/captures", StaticFiles(directory="captures"), name="captures")

@app.on_event("startup")
async def startup_event():
    global main_loop
    # get_camera()
    main_loop = asyncio.get_running_loop()
    asyncio.create_task(notify_clients())
    # ✅ pass args.video biar kepakai
    threading.Thread(target=capture_frames, args=(args.video,), daemon=True).start()
    threading.Thread(target=detect_and_classify, daemon=True).start()


@app.on_event('shutdown')
async def shutdown_event():
    if camera: 
        camera.disconnect()

if __name__ == "__main__":
    if args.api:
        print(f"🚀 Running API mode on http://0.0.0.0:{RUNNING_PORT}")
        start_scheduler()
        uvicorn.run("predict_1_model_gabung:app", host="0.0.0.0", port=RUNNING_PORT)
    else:
        start_scheduler()
        # Jangan pakai capture_frames di sini
        detect_and_classify()

        # Tambahin ini biar window bisa ditutup normal
        cv2.destroyAllWindows()
