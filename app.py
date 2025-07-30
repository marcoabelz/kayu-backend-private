from fastapi import FastAPI, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import cv2
import numpy as np
import datetime
import os

app = FastAPI()
model = YOLO("models/ripe/ripe_v3.5.pt")

@app.post("/predict")
async def predict(file: UploadFile):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # ROI Box
    h, w, _ = frame.shape
    roi_size = 350
    x1, y1 = w//2 - roi_size//2, h//2 - roi_size//2
    x2, y2 = x1 + roi_size, y1 + roi_size
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    results = model.predict(frame, conf=0.8, verbose=False)[0]

    # Ambil top prediction
    prediction = "unknown"
    confidence = 0.0
    if len(results.boxes) > 0:
        top_box = results.boxes[0]
        prediction = model.names[int(top_box.cls[0])]
        confidence = float(top_box.conf[0])

    timestamp = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    return JSONResponse({
        "timestamp": timestamp,
        "ai_prediction": prediction,
        "ai_confidence": confidence
    })
