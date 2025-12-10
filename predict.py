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

from app_config import (CONF_THRESHOLD, DEFECT_MINIMUM_SIZE, ENABLE_WEBHOOK,
                        FRONTEND_URL, IMAGE_SOURCE_PATH, RUNNING_PORT,
                        SOURCE_TYPE, VIDEO_SOURCE_PATH, WEBHOOK_PREVIEW_MODE,
                        camera, clients, current_truck_id, event_queue,
                        frame_queue, lock, main_loop, model, result_queue)
from helpers.tracking import (cleanup_old_tracks, is_same_object,
                              last_frame_time, should_skip_duplicate,
                              tracked_objects, update_last_saved_tracks)
from helpers.webhook import preview_webhook, send_webhook
from services.bounding_box import draw_boxes_with_cuts
from services.camera_source import capture_frames_from_camera, get_camera
from services.image_source import capture_frames_from_image
from services.save_detection_result import (create_defect_only_image,
                                            handle_detection_result,
                                            save_individual_defects)
from services.video_source import capture_frames_from_video


class TruckRequest(BaseModel):
    truck_id: str


# ===================== INIT =====================
logging.getLogger("ultralytics").setLevel(logging.WARNING)

for folder in ["captures", os.path.join("captures", "results"), os.path.join("captures", "errors")]:
    os.makedirs(folder, exist_ok=True)

def detect_defects():
    """Enhanced detection with configurable save mode"""
    from app_config import SAVE_MODE
    
    print(f"🚀 WOOD DEFECT DETECTION STARTED (Source: {SOURCE_TYPE.upper()})")
    print(f"🎯 Enhanced: NMS applied BEFORE drawing + payload")
    print(f"📁 Save Mode: {SAVE_MODE.upper()}")
    
    frame_count = 0
    last_save_time = time.time()
    save_interval = 1.0
    last_cleanup_time = time.time()
    last_activity_check = time.time()
    
    while True:
        if frame_queue.empty():
            time.sleep(0.001)
            current_time = time.time()
            if current_time - last_activity_check > 5.0:
                time_since_last_frame = current_time - last_frame_time
                if time_since_last_frame > 5.0:
                    print(f"⚠️  No frames for {time_since_last_frame:.1f}s")
                last_activity_check = current_time
            continue
        
        frame = frame_queue.get()
        if frame is None:
            print("🎬 Video ended")
            break
        
        frame_count += 1
        current_time = time.time()
        last_activity_check = current_time
        
        # YOLO tracking
        results = model.track(
            frame, 
            conf=CONF_THRESHOLD,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]
        
        # Draw boxes with NMS applied
        annotated_frame, cut_frame, defects_found = draw_boxes_with_cuts(
            frame, results, 
            apply_nms=True,
            iou_threshold=0.8
        )
        
        # ==========================================
        # 🔧 CONFIGURABLE SAVE LOGIC
        # ==========================================
        if SAVE_MODE == "defect_only":
            # Original behavior: only save when defects detected
            should_check_save = (
                len(defects_found) > 0 and
                (current_time - last_save_time) >= save_interval
            )
        else:  # SAVE_MODE == "all"
            # Save everything: both PASS and FAIL
            should_check_save = (current_time - last_save_time) >= save_interval
        
        if should_check_save:
            # Filter by size
            valid_defects = [
                d for d in defects_found 
                if d['area'] >= DEFECT_MINIMUM_SIZE
            ]
            
            # Determine status
            status = "FAIL" if len(valid_defects) > 0 else "PASS"
            
            # ==========================================
            # Handle based on status
            # ==========================================
            if status == "FAIL":
            # Extract track_ids for defects
                track_ids = [d.get('track_id') for d in valid_defects if 'track_id' in d]
                track_ids = [tid for tid in track_ids if tid is not None]
                
                # Duplicate check for defects
                should_skip, skip_reason = should_skip_duplicate(
                    track_ids,
                    current_time,
                    cooldown=3.0,
                )
                
                if should_skip:
                    if frame_count % 30 == 0:
                        print(f"⏭️  SKIP: {skip_reason}")
                    
                    for tid in track_ids:
                        if tid in tracked_objects:
                            tracked_objects[tid]["last_seen"] = current_time
                    
                    last_save_time = current_time
                    continue
                
                # SAVE FAIL
                print(f"💾 SAVE: {len(valid_defects)} defect(s), tracks: {track_ids}, status: FAIL")
                
                # Get original frame (without annotations)
                original_frame = frame.copy()
                
                # ==========================================
                # 🔧 STEP 1: Prepare timestamp & paths FIRST
                # ==========================================
                date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
                results_dir = os.path.join("captures", "results", date_folder)
                os.makedirs(results_dir, exist_ok=True)
                main_image_path = f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                
                # ==========================================
                # 🔧 STEP 2: Save additional images BEFORE handle_detection_result
                # ==========================================
                
                # 1. Save cut frame
                cut_path = os.path.join(results_dir, f"{timestamp}_auto_cut.jpg")
                cv2.imwrite(cut_path, cut_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                
                # 2. Save defect-only image
                defect_only_frame = create_defect_only_image(original_frame, valid_defects)
                defect_only_path = os.path.join(results_dir, f"{timestamp}_auto_defect_only.jpg")
                cv2.imwrite(defect_only_path, defect_only_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                
                # 3. Save individual defect crops (NOW results_dir and timestamp exist!)
                valid_defects = save_individual_defects(
                    original_frame, 
                    valid_defects, 
                    results_dir, 
                    timestamp
                )
                
                print(f"VALID DEFECTS AFTER CROP: {[d.get('image_path') for d in valid_defects]}")
                
                # ==========================================
                # 🔧 STEP 3: Save main image & JSON with complete defects
                # ==========================================
                handle_detection_result(
                    annotated_frame,
                    False, True, "wood_defect",
                    timestamp,  # Pass existing timestamp
                    len(valid_defects), 
                    valid_defects  # Already has image_path filled
                )
                
                # Update tracking
                for defect in valid_defects:
                    if 'track_id' in defect and defect['track_id'] is not None:
                        tid = defect['track_id']
                        bbox = defect['bbox']
                        current_bbox = (
                            bbox['x_min'], bbox['y_min'],
                            bbox['x_max'], bbox['y_max']
                        )
                        is_same_object(tid, current_bbox, current_time)
                
                update_last_saved_tracks(track_ids, current_time)
                
                # ==========================================
                # Webhook with updated defect info
                # ==========================================
                if main_loop and ENABLE_WEBHOOK:
                    webhook_payload = {
                        "timestamp": datetime.datetime.now().isoformat(),
                        "image_path": main_image_path,
                        "image_cut_path": f"captures/results/{date_folder}/{timestamp}_auto_cut.jpg",
                        "image_defect_only_path": f"captures/results/{date_folder}/{timestamp}_auto_defect_only.jpg",
                        "total_defects": len(valid_defects),
                        "all_defects": valid_defects,
                        "status": "FAIL",
                        "capture_type": "auto",
                        "truck_id": current_truck_id,
                        "track_ids": track_ids
                    }
                    
                    if WEBHOOK_PREVIEW_MODE:
                        preview_webhook(webhook_payload)
                    
                    print(f"📡 Webhook: {len(valid_defects)} defects")
                    asyncio.run_coroutine_threadsafe(
                        send_webhook(webhook_payload),
                        main_loop
                    )
            
            else:  # status == "PASS"
                # SAVE PASS (only when SAVE_MODE == "all")
                print(f"💾 SAVE: No defects, status: PASS")
                
                date_folder, timestamp = handle_detection_result(
                    annotated_frame,
                    False, True, "wood_pass",  # Different category
                    "", 0, []  # No defects
                )
                
                # Update paths
                main_image_path = f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                
                # Webhook for PASS
                if main_loop and ENABLE_WEBHOOK:
                    webhook_payload = {
                        "timestamp": datetime.datetime.now().isoformat(),
                        "image_path": main_image_path,
                        "image_cut_path": None,  # No cut frame for PASS
                        "total_defects": 0,
                        "all_defects": [],
                        "status": "PASS",
                        "capture_type": "auto",
                        "truck_id": current_truck_id,
                        "track_ids": []
                    }
                    
                    if WEBHOOK_PREVIEW_MODE:
                        preview_webhook(webhook_payload)
                    
                    print(f"📡 Webhook: PASS status")
                    asyncio.run_coroutine_threadsafe(
                        send_webhook(webhook_payload),
                        main_loop
                    )
            
            last_save_time = current_time
        
        # Cleanup
        if current_time - last_cleanup_time > 10.0:
            cleanup_old_tracks(current_time)
            last_cleanup_time = current_time
        
        # Stream - annotated_frame already NMS-filtered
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
    
    if SOURCE_TYPE == "image":
        threading.Thread(target=capture_frames_from_image, daemon=True).start()
        source_info = f"IMAGE ({IMAGE_SOURCE_PATH})"
    elif SOURCE_TYPE == "video":
        threading.Thread(target=capture_frames_from_video, daemon=True).start()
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
        
        
        print("🚀 Running standalone mode (Press 'q' to quit, 's' to save)")
        
        if SOURCE_TYPE == "image":
            # Image source mode
            print(f"📷 Loading image from: {IMAGE_SOURCE_PATH}")
            frame = cv2.imread(IMAGE_SOURCE_PATH)
            if frame is None:
                print(f"❌ Error: Cannot load image from {IMAGE_SOURCE_PATH}")
                sys.exit(1)
            
            print("✅ Image loaded successfully")
            print("📝 Detection will run on this single image")
            
            # Run detection on image
            results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
            annotated_frame, cut_frame, defects_found = draw_boxes_with_cuts(frame, results)
            
            print(f"🔍 Found {len(defects_found)} defect(s)")
            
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
            
            print("💾 Press 's' to save, 'q' to quit")
            
            while True:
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
            
            cv2.destroyAllWindows()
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