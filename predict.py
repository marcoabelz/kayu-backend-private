import sys
import os
import datetime
import json
import glob
import threading
import asyncio
import cv2
import time
import numpy as np
from ultralytics import YOLO
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from dotenv import load_dotenv
from helpers.scheduler import start_scheduler
from queue import Queue
import logging
import torch

# Turn off ultralytics logger
logging.getLogger("ultralytics").setLevel(logging.WARNING)

# ===================== INIT =====================
load_dotenv()
files = {"video": ["production.mp4", "top-angle-landscape.mp4", "top-angle-potrait.mp4"], "image": []}
model_version = "v3"
sub_version = "5"
test_type = "webcam"
file_index = None

# Load model with optimization
model = YOLO(f"models/ripe/ripe_{model_version}.{sub_version}.pt")
if torch.cuda.is_available():
    model.to('cuda')  # Use GPU if available
else:
    logging.warning("GPU not available, fallback to CPU")
camera = None
lock = threading.Lock()
clients = []
frontend_url = os.getenv("FRONTEND_URL", "*")
running_port = int(os.getenv("RUNNING_PORT", "8000"))

# Queue for frame and event
frame_queue = Queue(maxsize=20)
event_queue = Queue(maxsize=20)

# ===================== CAMERA =====================
def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)  # Set low res
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce webcam buffer
    return camera

def draw_roi(frame):
    # Draw a static ROI box in the center (400x400 pixels)
    height, width = frame.shape[:2]
    roi_size = 400
    x1 = (width - roi_size) // 2
    y1 = (height - roi_size) // 2
    x2 = x1 + roi_size
    y2 = y1 + roi_size
    # Clip coordinates to avoid going outside the frame
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue box
    return frame

def save_result(annotated_frame, prediction, confidence, status, manual_capture=False):
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    base_dir = 'captures'
    results_dir = os.path.join(base_dir, "results", date_folder)
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    img_path_results = os.path.join(results_dir, f"{timestamp}_{'manual' if manual_capture else 'auto'}.jpg")
    meta_path_results = os.path.join(results_dir, f"{timestamp}_{'manual' if manual_capture else 'auto'}.json")

    cv2.imwrite(img_path_results, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    metadata = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": img_path_results,
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "status": status,
        "capture_type": "manual" if manual_capture else "auto"
    }
    with open(meta_path_results, "w") as f:
        json.dump(metadata, f, indent=2)

    if status == "FAIL":
        errors_dir = os.path.join(base_dir, "errors", date_folder)
        os.makedirs(errors_dir, exist_ok=True)
        img_path_errors = os.path.join(errors_dir, f"{timestamp}_{'manual' if manual_capture else 'auto'}.jpg")
        meta_path_errors = os.path.join(errors_dir, f"{timestamp}_{'manual' if manual_capture else 'auto'}.json")
        cv2.imwrite(img_path_errors, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        with open(meta_path_errors, "w") as f:
            json.dump(metadata, f, indent=2)

    return date_folder, timestamp

async def notify_clients():
    while True:
        if not event_queue.empty():
            event = event_queue.get()
            data = json.dumps(event)
            for client in clients[:]:
                try:
                    await client.send_text(data)
                except Exception:
                    clients.remove(client)
        await asyncio.sleep(0.05)

def process_frames():
    cam = get_camera()
    skip_frames = 3  # Process every 4th frame
    frame_count = 0
    tracked_ids = set()

    while True:
        with lock:
            success, frame = cam.read()
        if not success:
            break

        frame_count += 1
        if frame_count % skip_frames != 0:
            # Add ROI to the unprocessed frame
            frame_with_roi = draw_roi(frame.copy())
            _, buffer = cv2.imencode('.jpg', frame_with_roi, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            frame_queue.put(buffer.tobytes())
            continue

        # Proses YOLO
        results = model.track(frame, persist=True, conf=0.8, verbose=False, device='cuda' if torch.cuda.is_available() else 'cpu')[0]
        annotated_frame = results.plot()
        annotated_frame = draw_roi(annotated_frame)  # Add ROI to the processed frame

        for box in results.boxes:
            prediction = model.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            obj_id = int(box.id[0]) if box.id is not None else None

            # Simpan semua deteksi
            if obj_id not in tracked_ids:
                tracked_ids.add(obj_id)
                status = "FAIL" if prediction.lower() == "reject" else "PASS"
                date_folder, timestamp = save_result(annotated_frame, prediction, confidence, status)
                event = {
                    "id": timestamp,
                    "status": status,
                    "title": f"{status} Detected",
                    "description": f"Prediction={prediction} (conf={confidence:.2f})",
                    "timestamp": datetime.datetime.now().isoformat(),
                    "image_url": f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                }
                event_queue.put(event)

        _, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        frame_queue.put(buffer.tobytes())

def generate_frames():
    threading.Thread(target=process_frames, daemon=True).start()
    while True:
        if not frame_queue.empty():
            frame_bytes = frame_queue.get()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            time.sleep(0.005)

# ===================== FASTAPI =====================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/captures", StaticFiles(directory="captures"), name="captures")

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(notify_clients())

# Video Feed (Streaming) + Auto detect
@app.get("/api/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(),
                            media_type="multipart/x-mixed-replace; boundary=frame")

# Get results for today from metadata JSON in captures/results/[date]
@app.get("/api/results_today")
async def get_results_today():
    base_dir = 'captures'
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    folder_path = os.path.join(base_dir, "results", date_folder)
    if not os.path.exists(folder_path):
        return []

    events = []
    files = glob.glob(os.path.join(folder_path, "*.json"))
    for idx, meta_file in enumerate(files, 1):
        with open(meta_file, "r") as f:
            meta = json.load(f)
        events.append({
            "id": str(idx),
            "status": meta.get("status", "PASS"),
            "title": f"{meta['status']} Detected",
            "description": f"Prediction={meta['prediction']} (conf={meta['confidence']})",
            "timestamp": meta['timestamp'],
            "image_url": f"{base_dir}/results/{date_folder}/{os.path.basename(meta['image_path'])}",
            "capture_type": meta.get("capture_type", "auto")
        })
    return events

# Capture Reject (Manual) for Front-End by pressing button
@app.post("/api/capture_reject")
async def capture_reject():
    cam = get_camera()
    with lock:
        success, frame = cam.read()
    if not success:
        return JSONResponse(content={"message": "Failed to capture frame"}, status_code=500)
    
    annotated_frame = draw_roi(frame.copy())  # Tambah ROI biru
    date_folder, timestamp = save_result(annotated_frame, "reject", 1.0, "FAIL", manual_capture=True)
    event = {
        "id": timestamp,
        "status": "FAIL",
        "title": "FAIL Detected (Manual)",
        "description": "Prediction=reject (conf=1.00, manual capture)",
        "timestamp": datetime.datetime.now().isoformat(),
        "image_url": f"captures/results/{date_folder}/{timestamp}_manual.jpg",
        "capture_type": "manual"
    }
    event_queue.put(event)
    return JSONResponse(content={"message": "Reject frame captured", "event": event})

# WebSocket for real-time updates
@app.websocket("/ws/results")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.remove(websocket)

# ===================== ENTRY =====================
if __name__ == "__main__":
    if "--api" in sys.argv:
        print(f"🚀 Running API mode on http://0.0.0.0:{running_port}")
        start_scheduler()
        uvicorn.run("predict:app", host="0.0.0.0", port=running_port, reload=True)
    else:
        start_scheduler()
        cam = get_camera()
        while True:
            success, frame = cam.read()
            if not success:
                break
            frame = draw_roi(frame)  # Add ROI in webcam mode
            cv2.imshow("Camera", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                annotated_frame = draw_roi(frame.copy())  # Add Blue ROI
                date_folder, timestamp = save_result(annotated_frame, "reject", 1.0, "FAIL", manual_capture=True)
                event = {
                    "id": timestamp,
                    "status": "FAIL",
                    "title": "FAIL Detected (Manual)",
                    "description": "Prediction=reject (conf=1.00, manual capture)",
                    "timestamp": datetime.datetime.now().isoformat(),
                    "image_url": f"captures/results/{date_folder}/{timestamp}_manual.jpg",
                    "capture_type": "manual"
                }
                event_queue.put(event)
                print(f"Manual capture saved: {event['image_url']}")
        cam.release()
        cv2.destroyAllWindows()