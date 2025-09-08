import asyncio
import datetime
import glob
import json
import logging
import os
import sys
import threading
import time
from queue import Queue

import cv2
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

from helpers.hikrobot_camera import HikrobotCamera
from helpers.scheduler import start_scheduler
from helpers.webhook import send_webhook


class TruckRequest(BaseModel):
    truck_id: str

# ===================== INIT =====================
logging.getLogger("ultralytics").setLevel(logging.WARNING)
load_dotenv()

for folder in ["captures", os.path.join("captures", "results"), os.path.join("captures", "errors")]:
    os.makedirs(folder, exist_ok=True)

CAMERA_WIDTH = int(os.getenv("CAMERA_WIDTH", "320"))
CAMERA_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "240"))
CAMERA_FPS = int(os.getenv("CAMERA_FPS", "30"))
FRONTEND_URL = os.getenv("FRONTEND_URL", "*")
RUNNING_PORT = int(os.getenv("RUNNING_PORT", "8000"))

BORDER_THICKNESS = int(os.getenv("BORDER_THICKNESS", "2"))
FONT_SCALE = float(os.getenv("FONT_SCALE", "0.7"))
FONT_THICKNESS = int(os.getenv("FONT_THICKNESS", "2"))

ROI_SCALE = float(os.getenv("ROI_SCALE", "0.7"))

MODEL_SIZE = os.getenv("MODEL_SIZE", "n")
MODEL_VERSION = os.getenv("MODEL_VERSION", "det_v1")
CLS_MODEL_SIZE = os.getenv("CLS_MODEL_SIZE", "m")
CLS_MODEL_VERSION = os.getenv("CLS_MODEL_VERSION", "cls_v1")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.75"))
VOTE_THRESHOLD = int(os.getenv("VOTE_THRESHOLD", "3"))

ENABLE_WEBHOOK = os.getenv("ENABLE_WEBHOOK", "true").lower() == "true"

# DETECTION_MODEL_PATH = f"models/release_model/ripe_{MODEL_SIZE}_{MODEL_VERSION}.pt"
# CLASSIFY_MODEL_PATH = f"models/release_model/ripe_{CLS_MODEL_SIZE}_{CLS_MODEL_VERSION}.pt"
MODEL_PATH=f"models/release_models/classify_and_detect.pt"

current_truck_id=None
main_loop = None

# if not os.path.exists(DETECTION_MODEL_PATH):
#     raise FileNotFoundError(f"Model deteksi tidak ditemukan: {DETECTION_MODEL_PATH}")
# if not os.path.exists(CLASSIFY_MODEL_PATH):
#     raise FileNotFoundError(f"Model klasifikasi tidak ditemukan: {CLASSIFY_MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model gabungan tidak ditemukan: {MODEL_PATH}")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

model = YOLO(MODEL_PATH)
if device == 'cuda':
    model.to(device).half()

# detect_model = YOLO(DETECTION_MODEL_PATH)
# classify_model = YOLO(CLASSIFY_MODEL_PATH)
# if device == 'cuda':
#     detect_model.to(device).half()
#     classify_model.to(device).half()

# ===================== QUEUES & STATE =====================
camera = None
lock = threading.Lock()
clients = []
frame_queue = Queue(maxsize=5)
detect_queue = Queue(maxsize=5)
result_queue = Queue(maxsize=5)
event_queue = Queue(maxsize=10)

track_history = {}          # track_id -> {"label": None, "votes": 0, "final": None}
classified_labels = {}      # track_id -> (label, score)

# ===================== FUNCTIONS =====================
def get_camera():
    global camera
    if camera is None:
        camera = HikrobotCamera()
        camera.connect()
        # camera = cv2.VideoCapture(0)
        # camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        # camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        # camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        # camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return camera

def draw_roi(frame):
    # h, w = frame.shape[:2]
    # roi_size = int(min(w, h) * ROI_SCALE)
    # x1, y1 = (w - roi_size) // 2, (h - roi_size) // 2
    # x2, y2 = x1 + roi_size, y1 + roi_size
    # cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return frame

# def classify_crop(crop):
#     if crop.size == 0 or crop.ndim != 3 or crop.shape[2] not in [1, 3]:
#         return None, 0.0 
#     try:
#         cls_result = classify_model.predict(crop, verbose=False)[0]
#         if cls_result.probs is None:
#             print("Warning: No probability data from prediction")
#             return None, 0.0
#         cls_name = cls_result.names[int(cls_result.probs.top1)]
#         score = float(cls_result.probs.top1conf)  
#         return cls_name, score
#     except Exception as e:
#         print(f"Error in classification: {e}")
#         return None, 0.0

def draw_boxes(frame, results):
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        label = results.names[cls_id]
        score = float(box.conf[0])

        track_id = int(box.id[0]) if box.id is not None else None
        if track_id in classified_labels:
            label, score = classified_labels[track_id]

        color = (0, 0, 255) if "rej" in label.lower() else (0, 255, 0)
        text = f"{label} ({score:.2f})"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BORDER_THICKNESS)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
        cv2.rectangle(frame, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
        cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 255), FONT_THICKNESS)
    return frame

# MAIN FUNCTION FOR SCANNING RIPE
def save_result(annotated_frame, prediction, confidence, status, manual_capture=False,truck_id=None, bounding_box=None):

    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    results_dir = os.path.join("captures", "results", date_folder)
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    suffix = "manual" if manual_capture else "auto"

    img_path = os.path.join(results_dir, f"{timestamp}_{suffix}.jpg")
    meta_path = os.path.join(results_dir, f"{timestamp}_{suffix}.json")
    cv2.imwrite(img_path, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": img_path,
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "status": status,
        "capture_type": suffix,
        "truck_id": truck_id,
        "bounding_box": bounding_box
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # --- jika FAIL, salin juga ke folder errors ---
    if status == "FAIL":
        errors_dir = os.path.join("captures", "errors", date_folder)
        os.makedirs(errors_dir, exist_ok=True)
        err_img_path = os.path.join(errors_dir, f"{timestamp}_{suffix}.jpg")
        err_meta_path = os.path.join(errors_dir, f"{timestamp}_{suffix}.json")
        cv2.imwrite(err_img_path, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        with open(err_meta_path, "w") as ef:
            json.dump(meta, ef, indent=2)

    return date_folder, timestamp

def capture_frames():
    cam = get_camera()
    while True:
        with lock:
            frame = cam.grab_frame()
        if frame is None: 
            continue
        if not frame_queue.full():
            frame_queue.put(frame)
        time.sleep(0.001)

def detect_objects():
    while True:
        if frame_queue.empty():
            time.sleep(0.001)
            continue
        frame = frame_queue.get()
        results = model.track(frame, persist=True, conf=CONF_THRESHOLD, verbose=False)[0]
        if not detect_queue.full():
            detect_queue.put((frame, results))

def detect_and_classify():
    """Langsung deteksi + klasifikasi dengan model baru"""
    while True:
        if frame_queue.empty():
            time.sleep(0.001)
            continue

        frame = frame_queue.get()
        results = model.track(frame, persist=True, conf=CONF_THRESHOLD, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = results.names[cls_id]
            score = float(box.conf[0])
            status = "FAIL" if "rej" in label.lower() else "PASS"

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            annotated_frame = draw_roi(draw_boxes(frame.copy(), results))

            date_folder, timestamp = save_result(
                annotated_frame,
                label,
                score,
                status,
                manual_capture=False,
                truck_id=current_truck_id,
                bounding_box={"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2}
            )

            event_queue.put({
                "id": timestamp,
                "status": status,
                "title": f"{status} Detected",
                "description": f"Prediction={label} (conf={score:.2f}, truck_id={current_truck_id})",
                "timestamp": datetime.datetime.now().isoformat(),
                "image_url": f"captures/results/{date_folder}/{timestamp}_auto.jpg",
                "capture_type": "auto",
                "truck_id": current_truck_id
            })

            # Webhook payload
            webhook_payload = {
                "timestamp": datetime.datetime.now().isoformat(),
                "image_path": f"captures/results/{date_folder}/{timestamp}_auto.jpg",
                "prediction": label,
                "confidence": round(score, 2),
                "status": status,
                "capture_type": "auto",
                "truck_id": current_truck_id,
                "bounding_box": {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2}
            }

            if ENABLE_WEBHOOK and main_loop:
                asyncio.run_coroutine_threadsafe(
                    send_webhook(webhook_payload),
                    main_loop
                )

        # ✅ Streaming frame
        annotated_frame = draw_roi(draw_boxes(frame.copy(), results))
        _, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])

        if result_queue.full():
            try:
                result_queue.get_nowait()
            except:
                pass
        result_queue.put(buffer.tobytes())

# def classify_new_objects():
#     while True:
#         try:
#             if detect_queue.empty():
#                 time.sleep(0.001)
#                 continue
            
#             frame, det_results = detect_queue.get()

#             for box in det_results.boxes:
#                 track_id = int(box.id[0]) if box.id is not None else None
#                 if track_id is None:
#                     continue

#                 if track_id not in classified_labels:
#                     x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
#                     crop = frame[y1:y2, x1:x2]
#                     cls_name, score = classify_crop(crop)
#                     if cls_name:
#                         classified_labels[track_id] = (cls_name, score)
#                         track_history[track_id] = {"label": cls_name, "votes": 1, "final": None}
#                 else:
#                     cls_name, score = classified_labels[track_id]
#                     if track_history[track_id]["label"] == cls_name:
#                         track_history[track_id]["votes"] += 1
#                     else:
#                         track_history[track_id] = {"label": cls_name, "votes": 1, "final": None}

#                 if track_history[track_id]["votes"] >= VOTE_THRESHOLD and track_history[track_id]["final"] is None:
#                     final_label = track_history[track_id]["label"]
#                     track_history[track_id]["final"] = final_label
#                     status = "FAIL" if "rej" in final_label.lower() else "PASS"
#                     x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

#                     annotated_frame = draw_roi(draw_boxes(frame.copy(), det_results))

#                     date_folder, timestamp = save_result(
#                         annotated_frame, 
#                         final_label, 
#                         score, 
#                         status, 
#                         manual_capture=False, 
#                         truck_id=current_truck_id, 
#                         bounding_box={"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2}
#                     )

#                     event_queue.put({
#                         "id": timestamp,
#                         "status": status,
#                         "title": f"{status} Detected",
#                         "description": f"Prediction={final_label} (conf={score:.2f}, truck_id={current_truck_id})",
#                         "timestamp": datetime.datetime.now().isoformat(),
#                         "image_url": f"captures/results/{date_folder}/{timestamp}_auto.jpg",
#                         "capture_type": "auto",
#                         "truck_id": current_truck_id
#                     })

#                     # Payload for webhook
#                     webhook_payload = {
#                         "timestamp": datetime.datetime.now().isoformat(),
#                         "image_path": f"captures/results/{date_folder}/{timestamp}_auto.jpg",
#                         "prediction": final_label,
#                         "confidence": round(score, 2),
#                         "status": status,
#                         "capture_type": "auto",
#                         "truck_id": current_truck_id,
#                         "bounding_box": {
#                             "x_min": x1,
#                             "y_min": y1,
#                             "x_max": x2,
#                             "y_max": y2
#                         }
#                     }

#                     # Send webhook notification
#                     if ENABLE_WEBHOOK and main_loop:
#                         print("Sending webhook...")
#                         asyncio.run_coroutine_threadsafe(
#                             send_webhook(webhook_payload),
#                             main_loop
#                         )

#             # ✅ Selalu generate annotated frame untuk streaming
#             annotated_frame = draw_roi(draw_boxes(frame.copy(), det_results))
            
#             # ✅ Resize frame kalo terlalu besar (untuk performance)
#             height, width = annotated_frame.shape[:2]
#             if width > 800:  # Resize kalo lebih dari 800px
#                 scale = 800 / width
#                 new_width = int(width * scale)
#                 new_height = int(height * scale)
#                 annotated_frame = cv2.resize(annotated_frame, (new_width, new_height))
            
#             # ✅ Encode dengan quality lebih rendah untuk streaming
#             encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]  # Lower quality untuk streaming
#             _, buffer = cv2.imencode(".jpg", annotated_frame, encode_param)
            
#             # ✅ Put ke result queue dengan timeout
#             try:
#                 if result_queue.full():
#                     try:
#                         result_queue.get_nowait()  # Remove oldest frame
#                     except:
#                         pass
#                 result_queue.put(buffer.tobytes())
#             except:
#                 pass  # Skip jika queue full
                
#         except Exception as e:
#             print(f"❌ Error in classify_new_objects: {e}")
#             time.sleep(0.1)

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

async def notify_clients():
    while True:
        if not event_queue.empty():
            data = json.dumps(event_queue.get())
            for client in clients[:]:
                try:
                    await client.send_text(data)
                except Exception:
                    clients.remove(client)
        await asyncio.sleep(0.05)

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
    get_camera()
    main_loop = asyncio.get_running_loop()
    asyncio.create_task(notify_clients())
    threading.Thread(target=capture_frames, daemon=True).start()
    threading.Thread(target=detect_and_classify, daemon=True).start()


@app.on_event('shutdown')
async def shutdown_event():
    if camera: 
        camera.disconnect()

@app.get("/api/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame",
    headers={
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0",
        "Connection": "close"
    })

@app.get("/api/results_today")
async def get_results_today():
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    folder_path = os.path.join("captures", "results", date_folder)
    if not os.path.exists(folder_path):
        return []
    events = []
    for idx, meta_file in enumerate(glob.glob(os.path.join(folder_path, "*.json")), 1):
        with open(meta_file, "r") as f:
            meta = json.load(f)
        events.append({
            "id": str(idx),
            "status": meta.get("status", "PASS"),
            "title": f"{meta['status']} Detected",
            "description": f"Prediction={meta['prediction']} (conf={meta['confidence']})",
            "timestamp": meta["timestamp"],
            "image_url": f"captures/results/{date_folder}/{os.path.basename(meta['image_path'])}",
            "capture_type": meta.get("capture_type", "auto"),
        })
    return events

@app.post("/api/set_truck")
async def set_truck(request: TruckRequest):
    global current_truck_id
    current_truck_id = request.truck_id

@app.post("/api/capture_reject")
async def capture_reject():
    cam = get_camera()
    with lock:
        frame = cam.grab_frame()
    if frame is None:
            return JSONResponse(content={"error": "Failed to capture frame"}, status_code=500)
    
    annotated_frame = draw_roi(frame.copy())

    height, width, _ = frame.shape
    bounding_box = {
        "x_min": 0,
        "y_min": 0,
        "x_max":width,
        "y_max": height
    }

    date_folder, timestamp = save_result(
        annotated_frame,
        "Rej",
        1.0,
        "FAIL",
        manual_capture=True,
        truck_id=current_truck_id,
        bounding_box=bounding_box
    )

    event_queue.put({
        "id": timestamp,
        "status": "FAIL",
        "title": "FAIL Detected (Manual)",
        "description": "Prediction=Rej (conf=1.00, manual capture)",
        "timestamp": datetime.datetime.now().isoformat(),
        "image_url": f"captures/results/{date_folder}/{timestamp}_manual.jpg",
        "capture_type": "manual",
        "truck_id": current_truck_id,
        "bounding_box": bounding_box
    })

    # Payload for webhook
    webhook_payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": f"captures/results/{date_folder}/{timestamp}_manual.jpg",
        "prediction": "Rej",
        "confidence": 1.0,
        "status": "FAIL",
        "capture_type": "manual",
        "truck_id": current_truck_id,
        "bounding_box": bounding_box
    }

    if ENABLE_WEBHOOK and main_loop:
        print("Sending manual reject webhook...")
        asyncio.run_coroutine_threadsafe(
            send_webhook(webhook_payload),
            main_loop
        )
    return JSONResponse(content={"message": "Reject frame captured"})

@app.websocket("/ws/results")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.remove(websocket)

if __name__ == "__main__":
    if "--api" in sys.argv:
        print(f"🚀 Running API mode on http://0.0.0.0:{RUNNING_PORT}")
        start_scheduler()
        uvicorn.run("predict:app", host="0.0.0.0", port=RUNNING_PORT)
    else:
        start_scheduler()
        cam = get_camera()
        while True:
            frame = cam.grab_frame()
            if frame is None:
                continue
            results = model.track(frame, persist=True, conf=CONF_THRESHOLD,verbose=False)[0]
            annotated_frame = draw_boxes(frame.copy(), results)
            cv2.imshow("Camera", draw_roi(annotated_frame))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
        cam.disconnect()
        cv2.destroyAllWindows()
