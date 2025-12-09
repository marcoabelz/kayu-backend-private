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
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app_config import (BORDER_THICKNESS, CLASS_NAMES, CONF_THRESHOLD,
                        DEFECT_COLORS, DEFECT_MINIMUM_SIZE, DEFECT_SEVERITY,
                        ENABLE_WEBHOOK, FONT_SCALE, FONT_THICKNESS,
                        FRONTEND_URL, HORIZONTAL_DEFECT, IMAGE_FOLDER,
                        IMAGE_SOURCE_PATH, RUNNING_PORT, SOURCE_TYPE,
                        USE_IMAGE_SOURCE, VERTICAL_DEFECT, VIDEO_SOURCE_PATH,
                        WEBHOOK_PREVIEW_MODE, camera, clients,
                        current_truck_id, event_queue, frame_queue, lock,
                        main_loop, model, result_queue)
from helpers.webhook import send_webhook
from services.hikrobot_camera import HikrobotCamera
from services.save_detection_result import handle_detection_result


class TruckRequest(BaseModel):
    truck_id: str


# ===================== INIT =====================
logging.getLogger("ultralytics").setLevel(logging.WARNING)

for folder in ["captures", os.path.join("captures", "results"), os.path.join("captures", "errors")]:
    os.makedirs(folder, exist_ok=True)


def get_camera():
    """Initialize HikRobot camera"""
    global camera
    if camera is None:
        camera = HikrobotCamera()
        camera.connect()
    return camera


def get_defect_color(label):
    """Get color for defect type from config"""
    return DEFECT_COLORS.get(label.lower(), (0, 255, 0))


def get_defect_severity(label):
    """Get severity level for defect type from config"""
    return DEFECT_SEVERITY.get(label.lower(), "UNKNOWN")


def preview_webhook(payload):
    """
    Preview webhook payload in console and save to file
    Useful for frontend integration testing
    """
    print("\n" + "="*80)
    print("📡 WEBHOOK PAYLOAD PREVIEW")
    print("="*80)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("="*80 + "\n")
    
    # Save to file for easy reference
    preview_dir = "webhook_previews"
    os.makedirs(preview_dir, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    preview_file = os.path.join(preview_dir, f"webhook_{timestamp}.json")
    
    with open(preview_file, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Webhook preview saved to: {preview_file}\n")


def expand_bbox_life_eye(box, img_h, img_w):
    """Expand bounding box khusus untuk Life Eye (25% up, 60% down)"""
    x1, y1, x2, y2 = map(int, box)
    h = y2 - y1

    extra_up = int(0.25 * h)   # 25% ke atas
    extra_down = int(0.60 * h)   # 60% ke bawah

    y1_new = max(0, y1 - extra_up)
    y2_new = min(img_h, y2 + extra_down)

    return x1, y1_new, x2, y2_new


def apply_black_cut(img, box, direction="horizontal"):
    """Apply black cut untuk horizontal atau vertical defects"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    overlay = img.copy()

    if direction == "horizontal":
        # FULL WIDTH kiri → kanan
        cv2.rectangle(overlay, (0, y1), (W, y2), (0, 0, 0), -1)
    elif direction == "vertical":
        # FULL HEIGHT atas → bawah
        cv2.rectangle(overlay, (x1, 0), (x2, H), (0, 0, 0), -1)

    return overlay


def draw_boxes_with_cuts(frame, results):
    """
    Draw bounding boxes AND apply black cuts based on defect type
    Returns: (annotated_frame, cut_frame, defects_list)
    """
    H, W = frame.shape[:2]
    annotated = frame.copy()
    cut_frame = frame.copy()
    defects_list = []
    
    if results.boxes is None or len(results.boxes) == 0:
        return annotated, cut_frame, defects_list
    
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        
        # IMPORTANT: Pastikan cls_id tidak out of range
        if cls_id >= len(CLASS_NAMES):
            print(f"⚠️ WARNING: Invalid class ID {cls_id}, skipping...")
            continue
            
        label = CLASS_NAMES[cls_id]  # Pakai CLASS_NAMES dari config
        score = float(box.conf[0])
        
        # Get color based on defect type (case-insensitive)
        color = get_defect_color(label)
        
        # Calculate defect area
        defect_width = x2 - x1
        defect_height = y2 - y1
        defect_area = defect_width * defect_height
        
        # Draw bounding box on annotated frame
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, BORDER_THICKNESS)
        
        # Prepare text
        text = f"{label} ({score:.2f})"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
        
        # Draw text background
        cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
        
        # Draw text
        cv2.putText(
            annotated, text, (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE, (255, 255, 255),
            FONT_THICKNESS
        )
        
        # Apply black cuts based on defect type (case-insensitive matching)
        label_lower = label.lower()
        if label_lower == "life eye":
            box_to_use = expand_bbox_life_eye((x1, y1, x2, y2), H, W)
        else:
            box_to_use = (x1, y1, x2, y2)
        
        # Check if label is in horizontal or vertical defect list
        is_horizontal = any(label_lower == h.lower() for h in HORIZONTAL_DEFECT)
        is_vertical = any(label_lower == v.lower() for v in VERTICAL_DEFECT)
        
        if is_horizontal:
            cut_frame = apply_black_cut(cut_frame, box_to_use, "horizontal")
        elif is_vertical:
            cut_frame = apply_black_cut(cut_frame, box_to_use, "vertical")
        
        # Collect defect info
        defects_list.append({
            "class": label,
            "confidence": score,
            "severity": get_defect_severity(label),
            "bbox": {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2},
            "area": defect_area,
            "image_path": None  # Will be set after saving
        })
    
    return annotated, cut_frame, defects_list

# =====================================================
# VIDEO SOURCE MODE (for testing with video files)
# =====================================================
def capture_frames_from_video():
    """Capture frames from video file"""
    from app_config import VIDEO_SOURCE_PATH
    
    print(f"🎥 VIDEO SOURCE MODE: Loading from {VIDEO_SOURCE_PATH}")
    
    cap = cv2.VideoCapture(VIDEO_SOURCE_PATH)
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video file {VIDEO_SOURCE_PATH}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"✅ Video loaded:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Total frames: {total_frames}")
    print(f"   Duration: {duration:.2f}s")
    print(f"   Video will loop continuously...")
    
    frame_delay = 1.0 / fps if fps > 0 else 0.033
    
    while True:
        ret, frame = cap.read()
        
        # Loop video when finished
        if not ret:
            print("🔄 Video ended, restarting from beginning...")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        # Put frame to queue
        if not frame_queue.full():
            frame_queue.put(frame)
        
        time.sleep(frame_delay)


# =====================================================
# IMAGE SOURCE MODE (for testing with images)
# =====================================================
def capture_frames_from_image():
    """Capture frames from image file (loops the same image)"""
    print(f"📷 IMAGE SOURCE MODE: Loading from {IMAGE_SOURCE_PATH}")
    
    img = cv2.imread(IMAGE_SOURCE_PATH)
    if img is None:
        print(f"❌ Error: Cannot load image from {IMAGE_SOURCE_PATH}")
        return
    
    print(f"✅ Image loaded: {img.shape}")
    
    while True:
        # Put the same image to queue (simulating camera)
        if not frame_queue.full():
            frame_queue.put(img.copy())
        time.sleep(0.033)  # ~30 FPS simulation


# =====================================================
# CAMERA SOURCE MODE (for production with HikRobot)
# =====================================================
def capture_frames_from_camera():
    """Capture frames from HikRobot camera"""
    print("📷 CAMERA SOURCE MODE: Connecting to HikRobot camera...")
    cam = get_camera()
    print("✅ Camera connected")
    
    while True:
        with lock:
            frame = cam.grab_frame()
        if frame is None:
            continue
        if not frame_queue.full():
            frame_queue.put(frame)
        time.sleep(0.001)


def detect_defects():
    """
    Wood defect detection dengan black cuts
    Works with image, video, and camera source
    """
    print(f"🚀 WOOD DEFECT DETECTION STARTED (Source: {SOURCE_TYPE.upper()})")
    
    frame_count = 0
    last_save_time = time.time()
    save_interval = 1.0  # Save deteksi tiap 1 detik
    
    while True:
        if frame_queue.empty():
            time.sleep(0.001)
            continue
        
        frame = frame_queue.get()
        frame_count += 1
        
        # Run YOLO detection
        results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
        
        # Draw boxes & apply cuts
        annotated_frame, cut_frame, defects_found = draw_boxes_with_cuts(frame, results)
        
        # Check if we should save (ada defect + sudah lewat interval)
        current_time = time.time()
        should_save = (
            len(defects_found) > 0 and
            (current_time - last_save_time) >= save_interval
        )
        
        if should_save:
            # Filter small defects
            valid_defects = [
                d for d in defects_found 
                if d['area'] >= DEFECT_MINIMUM_SIZE
            ]
            
            if valid_defects:
                # # Ambil defect dengan confidence tertinggi sebagai primary
                # primary_defect = max(valid_defects, key=lambda x: x['confidence'])
                
                # print(f"💾 SAVE: {len(valid_defects)} defect(s) found, primary={primary_defect['class']}")
                
                # Save detection result (annotated frame with boxes)
                date_folder, timestamp = handle_detection_result(
                    annotated_frame,
                    # primary_defect['class'],
                    # primary_defect['confidence'],
                    # primary_defect['severity'],
                    # primary_defect['bbox'],
                    False, # is_manual
                    True,  # save_image
                    "wood_defect",
                    "",  # timestamp (auto-generate)
                    len(valid_defects),  # total_defects
                    valid_defects  # all_defects (will update image_path inside)
                )
                
                # Update image_path for each defect
                main_image_path = f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                for defect in valid_defects:
                    defect['image_path'] = main_image_path
                
                # OPTIONAL: Save cut frame juga (dengan suffix _cut)
                date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
                results_dir = os.path.join("captures", "results", date_folder)
                cut_path = os.path.join(results_dir, f"{timestamp}_auto_cut.jpg")
                cv2.imwrite(cut_path, cut_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                
                # Update image_path for each defect (for webhook)
                main_image_path = f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                for defect in valid_defects:
                    defect['image_path'] = main_image_path
                
                # Send webhook jika enabled
                if main_loop:
                    status = "PASS" if len(valid_defects) == 0 else "FAIL"
                    webhook_payload = {
                        "timestamp": datetime.datetime.now().isoformat(),
                        "image_path": f"captures/results/{date_folder}/{timestamp}_auto.jpg",
                        "image_cut_path": f"captures/results/{date_folder}/{timestamp}_auto_cut.jpg",
                        # "primary_defect": primary_defect['class'],
                        # "confidence": round(primary_defect['confidence'], 2),
                        # "severity": primary_defect['severity'],
                        "total_defects": len(valid_defects),
                        "all_defects": valid_defects,
                        "status": status,
                        "capture_type": "auto",
                        "truck_id": current_truck_id,
                    }
                    
                    # Preview webhook if enabled
                    if WEBHOOK_PREVIEW_MODE:
                        preview_webhook(webhook_payload)
                    
                    # Send webhook if enabled
                    if ENABLE_WEBHOOK:
                        print("📡 Sending webhook...")
                        asyncio.run_coroutine_threadsafe(
                            send_webhook(webhook_payload),
                            main_loop
                        )
                
                last_save_time = current_time
        
        # Streaming (show annotated frame)
        _, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if result_queue.full():
            try:
                result_queue.get_nowait()
            except:
                pass
        result_queue.put(buffer.tobytes())


def generate_frames():
    """Generate frames for video streaming"""
    while True:
        try:
            if not result_queue.empty():
                frame_bytes = result_queue.get()
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + 
                       frame_bytes + 
                       b"\r\n")
            else:
                time.sleep(0.01)
                continue
        except Exception as e:
            print(f"❌ Error in generate_frames: {e}")
            break


async def notify_clients():
    """WebSocket notification for frontend"""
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
app = FastAPI(title="Wood Defect Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if FRONTEND_URL == "*" else [FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/captures", StaticFiles(directory="captures"), name="captures")


@app.on_event("startup")
async def startup_event():
    global main_loop
    main_loop = asyncio.get_running_loop()
    asyncio.create_task(notify_clients())
    
    # Start frame capture based on source type
    from app_config import SOURCE_TYPE
    
    if SOURCE_TYPE == "image":
        threading.Thread(target=capture_frames_from_image, daemon=True).start()
        source_info = f"IMAGE ({IMAGE_SOURCE_PATH})"
    elif SOURCE_TYPE == "video":
        threading.Thread(target=capture_frames_from_video, daemon=True).start()
        from app_config import VIDEO_SOURCE_PATH
        source_info = f"VIDEO ({VIDEO_SOURCE_PATH})"
    else:  # camera
        threading.Thread(target=capture_frames_from_camera, daemon=True).start()
        source_info = "CAMERA (HikRobot)"
    
    threading.Thread(target=detect_defects, daemon=True).start()
    
    print(f"✅ Wood Defect Detection API Started - Source: {source_info}")



@app.on_event('shutdown')
async def shutdown_event():
    if camera and SOURCE_TYPE == "camera":
        camera.disconnect()
    print("👋 Server Shutdown")





@app.get("/api/video_feed")
async def video_feed():
    """Stream video with defect detection boxes"""
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "close"
        }
    )


@app.get("/api/results_today")
async def get_results_today():
    """Get all wood defect detections for today"""
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    folder_path = os.path.join("captures", "results", date_folder)
    if not os.path.exists(folder_path):
        return []
    
    events = []
    for meta_file in sorted(glob.glob(os.path.join(folder_path, "*.json")), reverse=True):
        try:
            with open(meta_file, "r") as f:
                meta = json.load(f)
                
                # Add display fields for frontend
                if "primary_defect" in meta:
                    meta["title"] = f"{meta['primary_defect']} Detected"
                    meta["description"] = f"{meta['primary_defect']} ({meta.get('severity', 'UNKNOWN')}) - {meta.get('total_defects', 1)} defect(s)"
                
                events.append(meta)
        except Exception as e:
            print(f"Error reading {meta_file}: {e}")
    
    return events


@app.get("/api/stats_today")
async def get_stats_today():
    """Get defect statistics for today"""
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    folder_path = os.path.join("captures", "results", date_folder)
    
    if not os.path.exists(folder_path):
        return {
            "total_inspections": 0,
            "total_defects": 0,
            "defect_counts": {},
            "severity_counts": {}
        }
    
    total_inspections = 0
    total_defects = 0
    defect_counts = {}
    severity_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    
    for json_file in glob.glob(os.path.join(folder_path, "*.json")):
        try:
            with open(json_file, "r") as f:
                data = json.load(f)
                total_inspections += 1
                
                # Count by defect type
                if "primary_defect" in data:
                    defect = data["primary_defect"]
                    defect_counts[defect] = defect_counts.get(defect, 0) + 1
                
                # Count by severity
                if "severity" in data:
                    sev = data["severity"]
                    if sev in severity_counts:
                        severity_counts[sev] += 1
                
                # Total defects
                total_defects += data.get("total_defects", 1)
                
        except Exception as e:
            print(f"Error reading {json_file}: {e}")
    
    return {
        "total_inspections": total_inspections,
        "total_defects": total_defects,
        "defect_counts": defect_counts,
        "severity_counts": severity_counts,
    }


@app.post("/api/set_truck")
async def set_truck(request: TruckRequest):
    """Set current truck ID for tracking"""
    global current_truck_id
    current_truck_id = request.truck_id
    return {"message": f"Truck ID set to {request.truck_id}"}


@app.post("/api/manual_capture")
async def manual_capture():
    """Manually capture and detect defects in current frame"""
    
    # Get frame based on source type
    if SOURCE_TYPE == "image":
        frame = cv2.imread(IMAGE_SOURCE_PATH)
        if frame is None:
            return JSONResponse(
                content={"error": f"Failed to load image from {IMAGE_SOURCE_PATH}"}, 
                status_code=500
            )
    elif SOURCE_TYPE == "video":
        # For video, get current frame from queue
        if frame_queue.empty():
            return JSONResponse(
                content={"error": "No frame available from video"}, 
                status_code=500
            )
        frame = frame_queue.queue[0]  # Get latest frame without removing
    else:  # camera
        cam = get_camera()
        with lock:
            frame = cam.grab_frame()
        
        if frame is None:
            return JSONResponse(
                content={"error": "Failed to capture frame from camera"}, 
                status_code=500
            )
    
    # Run detection
    results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    
    # Draw boxes & get defects
    annotated_frame, cut_frame, defects_found = draw_boxes_with_cuts(frame, results)
    
    if len(defects_found) == 0:
        return JSONResponse(content={
            "message": "No defects detected",
            "defects": []
        })
    
    # Filter small defects
    valid_defects = [
        d for d in defects_found 
        if d['area'] >= DEFECT_MINIMUM_SIZE
    ]
    
    if len(valid_defects) == 0:
        return JSONResponse(content={
            "message": "No significant defects detected (all too small)",
            "defects": []
        })
    
    # Save detection
    primary_defect = max(valid_defects, key=lambda x: x['confidence'])
    
    date_folder, timestamp = handle_detection_result(
        annotated_frame,
        # primary_defect['class'],
        # primary_defect['confidence'],
        # primary_defect['severity'],
        # primary_defect['bbox'],
         True, True, "wood_defect",
        "",  # timestamp (auto-generate)
        len(valid_defects),  # total_defects
        valid_defects  # all_defects
    )
    
    # Update image_path for each defect
    main_image_path = f"captures/results/{date_folder}/{timestamp}_manual.jpg"
    for defect in valid_defects:
        defect['image_path'] = main_image_path
    
    # Save cut frame also
    results_dir = os.path.join("captures", "results", date_folder)
    cut_path = os.path.join(results_dir, f"{timestamp}_manual_cut.jpg")
    cv2.imwrite(cut_path, cut_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    
    return JSONResponse(content={
        "message": "Manual capture successful",
        "timestamp": timestamp,
        "total_defects": len(valid_defects),
        "defects": valid_defects,
        "primary_defect": primary_defect['class']
    })


@app.websocket("/ws/results")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates"""
    await websocket.accept()
    clients.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.remove(websocket)


# ===================== MAIN =====================
if __name__ == "__main__":
    if "--api" in sys.argv:
        from app_config import SOURCE_TYPE, VIDEO_SOURCE_PATH
        
        if SOURCE_TYPE == "image":
            source_info = f"IMAGE ({IMAGE_SOURCE_PATH})"
        elif SOURCE_TYPE == "video":
            source_info = f"VIDEO ({VIDEO_SOURCE_PATH})"
        else:
            source_info = "CAMERA"
        
        print(f"🚀 Running API mode on http://0.0.0.0:{RUNNING_PORT}")
        print(f"📷 Source: {source_info}")
        uvicorn.run("predict:app", host="0.0.0.0", port=RUNNING_PORT, reload=False)
    else:
        # Standalone mode with OpenCV window
        from app_config import SOURCE_TYPE, VIDEO_SOURCE_PATH
        
        print("🚀 Running standalone mode (Press 'q' to quit, 's' to save)")
        
        if SOURCE_TYPE == "image":
            # ... existing image code ...
            pass
        
        elif SOURCE_TYPE == "video":
            # Video source standalone mode
            print(f"🎥 Loading video from: {VIDEO_SOURCE_PATH}")
            cap = cv2.VideoCapture(VIDEO_SOURCE_PATH)
            
            if not cap.isOpened():
                print(f"❌ Error: Cannot open video {VIDEO_SOURCE_PATH}")
                sys.exit(1)
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"✅ Video loaded (FPS: {fps})")
            print("💾 Press 's' to save detection, 'q' to quit")
            
            while True:
                ret, frame = cap.read()
                
                # Loop video
                if not ret:
                    print("🔄 Restarting video...")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                
                # Run detection
                results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
                annotated_frame, cut_frame, defects_found = draw_boxes_with_cuts(frame, results)
                
                # Show frames
                if frame.shape[1] > 800:
                    scale = 800 / frame.shape[1]
                    annotated_small = cv2.resize(annotated_frame, None, fx=scale, fy=scale)
                    cut_small = cv2.resize(cut_frame, None, fx=scale, fy=scale)
                else:
                    annotated_small = annotated_frame
                    cut_small = cut_frame
                
                combined = np.hstack([annotated_small, cut_small])
                cv2.imshow("Wood Defect Detection | Left: Annotated | Right: Cut", combined)
                
                key = cv2.waitKey(int(1000/fps)) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s") and len(defects_found) > 0:
                    valid_defects = [d for d in defects_found if d['area'] >= DEFECT_MINIMUM_SIZE]
                    if valid_defects:
                        _, ts = handle_detection_result(
                            annotated_frame, 
                            True, True, "wood_defect",
                            "", len(valid_defects), valid_defects
                        )
                        print(f"✅ Saved: {ts}")
            
            cap.release()
            cv2.destroyAllWindows()
        
        else:
            # Camera source mode
            print("📷 Connecting to HikRobot camera...")
            cam = get_camera()
            print("✅ Camera connected")
            
            while True:
                frame = cam.grab_frame()
                if frame is None:
                    continue
                
                # Run detection
                results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
                
                # Draw boxes & apply cuts
                annotated_frame, cut_frame, defects_found = draw_boxes_with_cuts(frame, results)
                
                # Show frames side by side
                if frame.shape[1] > 800:
                    scale = 800 / frame.shape[1]
                    annotated_small = cv2.resize(annotated_frame, None, fx=scale, fy=scale)
                    cut_small = cv2.resize(cut_frame, None, fx=scale, fy=scale)
                else:
                    annotated_small = annotated_frame
                    cut_small = cut_frame
                
                combined = np.hstack([annotated_small, cut_small])
                cv2.imshow("Wood Defect Detection | Left: Annotated | Right: Cut", combined)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s") and len(defects_found) > 0:
                    valid_defects = [d for d in defects_found if d['area'] >= DEFECT_MINIMUM_SIZE]
                    if valid_defects:
                        primary = max(valid_defects, key=lambda x: x['confidence'])
                        _, ts = handle_detection_result(
                            annotated_frame, 
                            True, True, "wood_defect",
                            "",  # timestamp
                            len(valid_defects),  # total_defects
                            valid_defects  # all_defects
                        )
                        print(f"✅ Saved: {ts}")
            
            cam.disconnect()
            cv2.destroyAllWindows()