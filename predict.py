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
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from dotenv import load_dotenv
from helpers.scheduler import start_scheduler

# ===================== INIT =====================
load_dotenv()
files = {"video": ["production.mp4", "top-angle-landscape.mp4", "top-angle-potrait.mp4"], "image": []}
model_version = "v3"
sub_version = "5"
test_type = "webcam"
file_index = None

model = YOLO(f"models/ripe/ripe_{model_version}.{sub_version}.pt")
camera = None
lock = threading.Lock()
clients = []
frontend_url = os.getenv("FRONTEND_URL", "*")
running_port = int(os.getenv("RUNNING_PORT", "8000"))

# ===================== CAMERA =====================
def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
    return camera

def save_reject(annotated_frame, prediction, confidence):
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    save_dir = os.path.join("errors", date_folder)
    os.makedirs(save_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    img_path = os.path.join(save_dir, f"{timestamp}.jpg")
    meta_path = os.path.join(save_dir, f"{timestamp}.json")

    cv2.imwrite(img_path, annotated_frame)
    # while not os.path.exists(img_path):
    #     time.sleep(0.1)

    metadata = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": img_path,
        "prediction": prediction,
        "confidence": round(confidence, 2)
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return date_folder, timestamp

async def notify_clients(event: dict):
    await asyncio.sleep(0.2)
    data = json.dumps(event)
    for client in clients:
        try:
            await client.send_text(data)
        except Exception:
            pass 
tracked_ids = set()
# def generate_frames():
#     cam = get_camera()
#     while True:
#         with lock:
#             success, frame = cam.read()
#         if not success:
#             break

#         results = model.predict(frame, conf=0.8, verbose=False)[0]
#         annotated_frame = results.plot()

#         prediction = "unknown"
#         confidence = 0.0
#         if len(results.boxes) > 0:
#             top_box = results.boxes[0]
#             prediction = model.names[int(top_box.cls[0])]
#             confidence = float(top_box.conf[0])

#         # Save and notify if reject detected
#         if prediction.lower() == "reject":
#             date_folder, timestamp = save_reject(annotated_frame, prediction, confidence)
#             event = {
#                 "id": datetime.datetime.now().strftime("%Y%m%d%H%M%S"),
#                 "status": "FAIL",
#                 "title": "Reject Detected",
#                 "description": f"Prediction={prediction} (conf={confidence:.2f})",
#                 "timestamp": datetime.datetime.now().isoformat(),
#                 "image_url": f"/errors/{date_folder}/{timestamp}.jpg"
#             }
#             asyncio.run(notify_clients(event))

#         _, buffer = cv2.imencode('.jpg', annotated_frame)
#         frame_bytes = buffer.tobytes()
#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
def generate_frames():
    cam = get_camera()
    while True:
        with lock:
            success, frame = cam.read()
        if not success:
            break

        # tracking mode biar ada object id
        results = model.track(frame, persist=True, conf=0.8, verbose=False)[0]
        annotated_frame = results.plot()

        for box in results.boxes:
            prediction = model.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            obj_id = int(box.id[0]) if box.id is not None else None

            # hanya ambil reject
            if prediction.lower() == "reject" and obj_id not in tracked_ids:
                tracked_ids.add(obj_id)
                date_folder, timestamp = save_reject(annotated_frame, prediction, confidence)
                event = {
                    "id": timestamp,
                    "status": "FAIL",
                    "title": "Reject Detected",
                    "description": f"Prediction={prediction} (conf={confidence:.2f})",
                    "timestamp": datetime.datetime.now().isoformat(),
                    "image_url": f"/errors/{date_folder}/{timestamp}.jpg"
                }
                asyncio.run(notify_clients(event))

        _, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ===================== FASTAPI =====================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# This line mounts the static files directory for serving error images (FRONTEND)
app.mount("/errors", StaticFiles(directory="errors"), name="errors")

@app.get("/api/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/rejects_today")
def get_rejects_today():
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    folder_path = os.path.join("errors", date_folder)
    if not os.path.exists(folder_path):
        return []

    events = []
    files = glob.glob(os.path.join(folder_path, "*.json"))
    for idx, meta_file in enumerate(files, 1):
        with open(meta_file, "r") as f:
            meta = json.load(f)
        events.append({
            "id": str(idx),
            "status": "FAIL",
            "title": "Reject Detected",
            "description": f"Prediction={meta['prediction']} (conf={meta['confidence']})",
            "timestamp": meta['timestamp'],
            "image_url": f"errors/{date_folder}/{os.path.basename(meta['image_path'])}"
        })
    return events

@app.websocket("/ws/rejects")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.append(websocket)
    try:
        while True:
            # Keep the connection alive
            await asyncio.sleep(5)  
    except WebSocketDisconnect:
        clients.remove(websocket)


# ===================== ENTRY =====================
if __name__ == "__main__":
    # Run in API mode if --api argument is provided
    if "--api" in sys.argv:
        print("🚀 Running API mode on http://0.0.0.0:{running_port}")
        start_scheduler()
        uvicorn.run("predict:app", host="0.0.0.0", port=running_port, reload=True)
    else:
        # Run in webcam mode
        start_scheduler()
        cam = get_camera()
        while True:
            _, frame = cam.read()
            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cam.release()
        cv2.destroyAllWindows()
