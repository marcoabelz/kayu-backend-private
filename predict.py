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
import uvicorn
import logging
import torch
from ultralytics import YOLO
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from helpers.scheduler import start_scheduler
from queue import Queue

# ===================== INIT =====================
logging.getLogger("ultralytics").setLevel(logging.WARNING)
load_dotenv()

files = {"video": ["production.mp4", "top-angle-landscape.mp4", "top-angle-potrait.mp4"], "image": []}
model_version = "v3"
sub_version = "5"

# Select device automatically
if torch.cuda.is_available():
    device = 'cuda'
    print("GPU detected, using CUDA (half precision)")
else:
    device = 'cpu'
    print("No GPU detected, using CPU")

# Load YOLO model
# model = YOLO(f"models/release_model/ripe_n_det_v1.pt")
model = YOLO(f"models/ripe/ripe_{model_version}.{sub_version}.pt")
print(model, "Model Loaded")
if device == 'cuda':
    model.to(device).half()
else:
    model.to(device)

# Camera settings from .env
CAMERA_WIDTH = int(os.getenv("CAMERA_WIDTH", "320"))
CAMERA_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "240"))
CAMERA_FPS = int(os.getenv("CAMERA_FPS", "30"))

camera = None
lock = threading.Lock()
clients = []
frontend_url = os.getenv("FRONTEND_URL", "*")
running_port = int(os.getenv("RUNNING_PORT", "8000"))

frame_queue = Queue(maxsize=10)    # raw frames from camera
result_queue = Queue(maxsize=5)    # processed (annotated) frames
event_queue = Queue(maxsize=10)

# ===================== CAMERA =====================
def get_camera():
    """Initialize and return camera instance with predefined settings"""
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera

def draw_roi(frame):
    """Draw a central ROI box with relative size"""
    height, width = frame.shape[:2]
    roi_scale = 0.8  # 80% of the smallest side of the frame
    roi_size = int(min(width, height) * roi_scale)
    x1 = (width - roi_size) // 2
    y1 = (height - roi_size) // 2
    x2 = x1 + roi_size
    y2 = y1 + roi_size
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return frame

def save_result(annotated_frame, prediction, confidence, status, manual_capture=False):
    """Save annotated frame and metadata to results folder, also save to errors if FAIL"""
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    base_dir = 'captures'
    results_dir = os.path.join(base_dir, "results", date_folder)
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = 'manual' if manual_capture else 'auto'
    img_path_results = os.path.join(results_dir, f"{timestamp}_{suffix}.jpg")
    meta_path_results = os.path.join(results_dir, f"{timestamp}_{suffix}.json")

    cv2.imwrite(img_path_results, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    metadata = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": img_path_results,
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "status": status,
        "capture_type": suffix
    }
    with open(meta_path_results, "w") as f:
        json.dump(metadata, f, indent=2)

    if status == "FAIL":
        errors_dir = os.path.join(base_dir, "errors", date_folder)
        os.makedirs(errors_dir, exist_ok=True)
        img_path_errors = os.path.join(errors_dir, f"{timestamp}_{suffix}.jpg")
        meta_path_errors = os.path.join(errors_dir, f"{timestamp}_{suffix}.json")
        cv2.imwrite(img_path_errors, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        with open(meta_path_errors, "w") as f:
            json.dump(metadata, f, indent=2)

    return date_folder, timestamp

# ===================== BACKGROUND TASK =====================
def capture_frames():
    """Continuously capture frames from camera and push them to queue"""
    cam = get_camera()
    while True:
        with lock:
            success, frame = cam.read()
        if not success:
            continue
        if not frame_queue.full():
            frame_queue.put(frame)
        time.sleep(0.005)  # small delay to reduce CPU usage

def process_frames():
    """Process frames using YOLO tracking and push annotated results to queue"""
    processed_ids = set()
    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()
            results = model.track(frame, persist=True, conf=0.6, verbose=False, device=device)[0]
            annotated_frame = results.plot()
            annotated_frame = draw_roi(annotated_frame)

            for box in results.boxes:
                track_id = int(box.id[0]) if box.id is not None else None
                if track_id is None or track_id in processed_ids:
                    continue
                prediction = model.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                status = "FAIL" if prediction.lower() == "reject" else "PASS"
                date_folder, timestamp = save_result(annotated_frame, prediction, confidence, status)
                event_queue.put({
                    "id": timestamp,
                    "status": status,
                    "title": f"{status} Detected",
                    "description": f"Prediction={prediction} (conf={confidence:.2f})",
                    "timestamp": datetime.datetime.now().isoformat(),
                    "image_url": f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                })
                processed_ids.add(track_id)

            _, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not result_queue.full():
                result_queue.put(buffer.tobytes())
        else:
            time.sleep(0.005)

def generate_frames():
    """Generate MJPEG stream from processed frames"""
    while True:
        if not result_queue.empty():
            frame_bytes = result_queue.get()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            time.sleep(0.005)

async def notify_clients():
    """Send detection events to all connected websocket clients"""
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
    """Start background threads and websocket notification"""
    asyncio.create_task(notify_clients())
    threading.Thread(target=capture_frames, daemon=True).start()
    threading.Thread(target=process_frames, daemon=True).start()

@app.get("/api/video_feed")
async def video_feed():
    """Return MJPEG video feed"""
    return StreamingResponse(generate_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/results_today")
async def get_results_today():
    """Return all detection results for today"""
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

@app.post("/api/capture_reject")
async def capture_reject():
    """Manually capture frame and save as reject"""
    cam = get_camera()
    with lock:
        success, frame = cam.read()
    if not success:
        return JSONResponse(content={"message": "Failed to capture frame"}, status_code=500)
    
    annotated_frame = draw_roi(frame.copy())
    date_folder, timestamp = save_result(annotated_frame, "reject", 1.0, "FAIL", manual_capture=True)
    event_queue.put({
        "id": timestamp,
        "status": "FAIL",
        "title": "FAIL Detected (Manual)",
        "description": "Prediction=reject (conf=1.00, manual capture)",
        "timestamp": datetime.datetime.now().isoformat(),
        "image_url": f"captures/results/{date_folder}/{timestamp}_manual.jpg",
        "capture_type": "manual"
    })
    return JSONResponse(content={"message": "Reject frame captured"})

@app.websocket("/ws/results")
async def websocket_endpoint(websocket: WebSocket):
    """Handle websocket connections for real-time detection results"""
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
        uvicorn.run("predict:app", host="0.0.0.0", port=running_port)
    else:
        start_scheduler()
        cam = get_camera()
        while True:
            success, frame = cam.read()
            if not success:
                break
            frame = draw_roi(frame)
            cv2.imshow("Camera", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                annotated_frame = draw_roi(frame.copy())
                date_folder, timestamp = save_result(annotated_frame, "reject", 1.0, "FAIL", manual_capture=True)
                event_queue.put({
                    "id": timestamp,
                    "status": "FAIL",
                    "title": "FAIL Detected (Manual)",
                    "description": "Prediction=reject (conf=1.00, manual capture)",
                    "timestamp": datetime.datetime.now().isoformat(),
                    "image_url": f"captures/results/{date_folder}/{timestamp}_manual.jpg",
                    "capture_type": "manual"
                })
                print(f"Manual capture saved: captures/results/{date_folder}/{timestamp}_manual.jpg")
        cam.release()
        cv2.destroyAllWindows()
# ===================== END OF FILE =====================