import asyncio
import datetime
import json
import logging
import os
import sys
import threading
import time

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app_config import (BACKEND_API_VER, BACKEND_URL, CONF_THRESHOLD,
                        DEFECT_MINIMUM_SIZE, ENABLE_WEBHOOK, FRONTEND_URL,
                        IMAGE_SOURCE_PATH, RUNNING_PORT, SAVE_MODE,
                        SOURCE_TYPE, VIDEO_SOURCE_PATH, WEBHOOK_PREVIEW_MODE,
                        WEBHOOK_SECRET, camera, clients, current_truck_id,
                        event_queue, frame_queue, lock, main_loop, model,
                        result_queue)
from helpers.duplicate_detector import get_detector
from helpers.fps_counter import draw_fps_on_frame
from helpers.tracking import last_frame_time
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

# def detect_defects():
#     """Enhanced detection with unified duplicate prevention + FPS counter"""
    
#     print(f"🚀 WOOD DEFECT DETECTION STARTED (Source: {SOURCE_TYPE.upper()})")
#     print(f"🎯 Unified duplicate detection enabled")
#     print(f"📁 Save Mode: {SAVE_MODE.upper()}")
    
#     # Get duplicate detector
#     detector = get_detector()
    
#     frame_count = 0
#     last_save_time = time.time()
#     save_interval = 1.0
#     last_activity_check = time.time()
    
#     # 🔥 FPS Counter Variables
#     fps_start_time = time.time()
#     fps_frame_count = 0
#     current_fps = 0.0
#     fps_update_interval = 1.0  # Update FPS every 1 second
#     last_fps_print = time.time()
    
#     # 🔥 Enable tracking for VIDEO and CAMERA
#     use_tracking = SOURCE_TYPE in ["video", "camera"]
#     print(f"🎯 YOLO Tracking: {'ENABLED' if use_tracking else 'DISABLED'}")
    
#     while True:
#         if frame_queue.empty():
#             time.sleep(0.001)
#             current_time = time.time()
#             if current_time - last_activity_check > 5.0:
#                 time_since_last_frame = current_time - last_frame_time
#                 if time_since_last_frame > 5.0:
#                     print(f"⚠️  No frames for {time_since_last_frame:.1f}s")
#                 last_activity_check = current_time
#             continue
        
#         frame = frame_queue.get()
#         if frame is None:
#             print("🎬 Video ended")
#             break
        
#         frame_count += 1
#         fps_frame_count += 1
#         current_time = time.time()
#         last_activity_check = current_time
        
#         # 🔥 Calculate FPS
#         fps_elapsed = current_time - fps_start_time
#         if fps_elapsed >= fps_update_interval:
#             current_fps = fps_frame_count / fps_elapsed
            
#             # Print FPS every 1 second
#             if current_time - last_fps_print >= 1.0:
#                 print(f"⚡ FPS: {current_fps:.2f} | Frame: {frame_count}")
#                 last_fps_print = current_time
            
#             # Reset FPS counter
#             fps_start_time = current_time
#             fps_frame_count = 0
        
#         # 🔥 YOLO with/without tracking
#         if use_tracking:
#             results = model.track(
#                 frame, 
#                 conf=CONF_THRESHOLD,
#                 persist=True,
#                 # tracker="bytetrack.yaml",
#                 verbose=False
#             )[0]
#         else:
#             results = model.predict(
#                 frame, 
#                 conf=CONF_THRESHOLD,
#                 verbose=False
#             )[0]
        
#         # Draw boxes with NMS applied
#         annotated_frame, cut_frame, defects_found = draw_boxes_with_cuts(
#             frame, results, 
#             apply_nms=True,
#             iou_threshold=0.8
#         )
        
#         # Filter by size
#         valid_defects = [
#             d for d in defects_found 
#             if d['area'] >= DEFECT_MINIMUM_SIZE
#         ]

#         # Check if there's ANY object detected
#         has_objects = len(results.boxes) > 0 # type: ignore
#         for box in results.boxes:  # type: ignore
#             x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
#             # Batas mulai detect, semakin kecil berati semakin ke atas
#             if (y1 > 1350 and SOURCE_TYPE != 'image'):
#                 continue

#             print(f"Y1: {y1}")
#             # Batas akhir detect, semakin besar berati semakin ke bawah
#             if (y1 < 300 and SOURCE_TYPE != 'image'):
#                 continue


#             # Determine status
#             status = "FAIL" if len(valid_defects) > 0 else "PASS"

#             # Check if we should save based on mode
#             should_save = False
#             if SAVE_MODE == "defect_only":
#                 should_save = (status == "FAIL" and (current_time - last_save_time) >= save_interval)
#             else:  # SAVE_MODE == "all"
#                 should_save = (
#                     has_objects and
#                     (current_time - last_save_time) >= save_interval
#                 )
            
#             # ==========================================
#             # 🔥 UNIFIED DUPLICATE CHECK
#             # ==========================================
#             if should_save and status == "FAIL":
#                 # Check for duplicates using unified detector
#                 should_skip, skip_reason = detector.should_skip(
#                     valid_defects,
#                     current_time,
#                     SOURCE_TYPE
#                 )
                
#                 if should_skip:
#                     if frame_count % 30 == 0:
#                         # print(f"⏭️  SKIP: {skip_reason}")
#                         stats = detector.get_stats()
#                         # print(f"   Stats: {stats}")
                    
#                     # Update last_save_time to prevent immediate retry
#                     last_save_time = current_time
                    
#                     # 🔥 Draw FPS on frame before streaming
#                     annotated_frame = draw_fps_on_frame(annotated_frame, current_fps)
                    
#                     # Update stream
#                     _, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
#                     if result_queue.full():
#                         try:
#                             result_queue.get_nowait()
#                         except:
#                             pass
#                     result_queue.put(buffer.tobytes())
                    
#                     continue
            
#             # ==========================================
#             # SAVE LOGIC
#             # ==========================================
#             if should_save:
                
#                 if status == "FAIL":
#                     # Extract track info for logging
#                     track_ids = [d.get('track_id') for d in valid_defects if 'track_id' in d]
#                     track_ids_str = str([tid for tid in track_ids if tid is not None])
                    
#                     print(f"💾 SAVE FAIL: {len(valid_defects)} defect(s), tracks: {track_ids_str} | FPS: {current_fps:.2f}")
                    
#                     # Get original frame (without annotations)
#                     original_frame = frame.copy()
                    
#                     # Prepare timestamp & paths
#                     date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
#                     timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
#                     results_dir = os.path.join("captures", "results", date_folder)
#                     os.makedirs(results_dir, exist_ok=True)
#                     main_image_path = f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                    
#                     # Save cut frame
#                     cut_path = os.path.join(results_dir, f"{timestamp}_auto_cut.jpg")
#                     cv2.imwrite(cut_path, cut_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    
#                     # Save defect-only image
#                     defect_only_frame = create_defect_only_image(original_frame, valid_defects)
#                     defect_only_path = os.path.join(results_dir, f"{timestamp}_auto_defect_only.jpg")
#                     cv2.imwrite(defect_only_path, defect_only_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    
#                     # Save individual defect crops
#                     valid_defects = save_individual_defects(
#                         original_frame, 
#                         valid_defects, 
#                         results_dir, 
#                         timestamp
#                     )
                    
#                     # Save main image & JSON
#                     handle_detection_result(
#                         annotated_frame,
#                         False, True, "wood_defect",
#                         timestamp,
#                         len(valid_defects), 
#                         valid_defects
#                     )
                    
#                     # Webhook
#                     if main_loop and ENABLE_WEBHOOK:
#                         webhook_payload = {
#                             "timestamp": datetime.datetime.now().isoformat(),
#                             "image_path": main_image_path,
#                             "image_cut_path": f"captures/results/{date_folder}/{timestamp}_auto_cut.jpg",
#                             "total_defects": len(valid_defects),
#                             "all_defects": valid_defects,
#                             "status": "FAIL",
#                             "capture_type": "auto",
#                             "truck_id": current_truck_id,
#                         }
                        
#                         if WEBHOOK_PREVIEW_MODE:
#                             preview_webhook(webhook_payload)
                        
#                         try:
#                             asyncio.run_coroutine_threadsafe(
#                                 send_webhook(webhook_payload),
#                                 main_loop
#                             )
#                             print(f"✅ Webhook sent")
#                         except Exception as e:
#                             print(f"❌ Webhook error: {e}")
                
#                 else:  # status == "PASS"
#                     print(f"💾 SAVE PASS | FPS: {current_fps:.2f}")
                    
#                     date_folder, timestamp = handle_detection_result(
#                         annotated_frame,
#                         False, True, "wood_pass",
#                         "", 0, []
#                     )
                    
#                     main_image_path = f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                    
#                     # Webhook for PASS
#                     if main_loop and ENABLE_WEBHOOK:
#                         webhook_payload = {
#                             "timestamp": datetime.datetime.now().isoformat(),
#                             "image_path": main_image_path,
#                             "image_cut_path": None,
#                             "total_defects": 0,
#                             "all_defects": [],
#                             "status": "PASS",
#                             "capture_type": "auto",
#                             "truck_id": current_truck_id,
#                         }
                        
#                         if WEBHOOK_PREVIEW_MODE:
#                             preview_webhook(webhook_payload)
                        
#                         try:
#                             asyncio.run_coroutine_threadsafe(
#                                 send_webhook(webhook_payload),
#                                 main_loop
#                             )
#                         except Exception as e:
#                             print(f"❌ Webhook error: {e}")
                
#                 last_save_time = current_time
            
#             # 🔥 Draw FPS on frame before streaming
#             annotated_frame = draw_fps_on_frame(annotated_frame, current_fps)
            
#             # Stream
#             _, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
#             if result_queue.full():
#                 try:
#                     result_queue.get_nowait()
#                 except:
#                     pass
#             result_queue.put(buffer.tobytes())

def redraw_boxes_for_defects(frame, defects_list):
    """
    Redraw bounding boxes ONLY for specified defects (in-zone)
    
    Args:
        frame: Original frame (without any annotations)
        defects_list: List of defects to draw (already filtered)
    
    Returns:
        annotated_frame: Frame with boxes only for filtered defects
    """
    import cv2
    annotated_frame = frame.copy()
    
    for defect in defects_list:
        bbox = defect['bbox']
        x1, y1, x2, y2 = bbox['x_min'], bbox['y_min'], bbox['x_max'], bbox['y_max']
        
        label = defect['class']
        conf = defect['confidence']
        track_id = defect.get('track_id')
        
        # Color based on class
        if 'dead' in label.lower():
            color = (0, 0, 255)  # Red for dead eye
        elif 'live' in label.lower():
            color = (0, 165, 255)  # Orange for live eye
        elif 'marrow' in label.lower():
            color = (0, 255, 255)  # Yellow for marrow
        else:
            color = (255, 0, 0)  # Blue for others
        
        # Draw rectangle
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
        
        # Prepare label text
        if track_id is not None:
            label_text = f"ID:{track_id} {label} {conf:.2f}"
        else:
            label_text = f"{label} {conf:.2f}"
        
        # Draw label background
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated_frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
        
        # Draw label text
        cv2.putText(
            annotated_frame,
            label_text,
            (x1 + 5, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
    
    return annotated_frame


def detect_defects():
    """Enhanced detection with zone filter + redraw for clean output"""
    
    print(f"🚀 WOOD DEFECT DETECTION STARTED (Source: {SOURCE_TYPE.upper()})")
    print(f"🎯 Unified duplicate detection enabled")
    print(f"📁 Save Mode: {SAVE_MODE.upper()}")
    
    # Get duplicate detector
    detector = get_detector()
    
    frame_count = 0
    last_save_time = time.time()
    save_interval = 1.0
    last_activity_check = time.time()
    
    # FPS Counter Variables
    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps = 0.0
    fps_update_interval = 1.0
    last_fps_print = time.time()
    
    # DETECTION ZONE CONFIG
    DETECTION_ZONE_START_Y = 1350  # Entry line
    DETECTION_ZONE_END_Y = 300     # Exit line
    
    print(f"📏 Detection Zone: {DETECTION_ZONE_END_Y} <= y1 <= {DETECTION_ZONE_START_Y}")
    
    # Enable tracking
    use_tracking = SOURCE_TYPE in ["video", "camera"]
    print(f"🎯 YOLO Tracking: {'ENABLED' if use_tracking else 'DISABLED'}")
    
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
        fps_frame_count += 1
        current_time = time.time()
        last_activity_check = current_time
        
        # Calculate FPS
        fps_elapsed = current_time - fps_start_time
        if fps_elapsed >= fps_update_interval:
            current_fps = fps_frame_count / fps_elapsed
            
            if current_time - last_fps_print >= 1.0:
                print(f"⚡ FPS: {current_fps:.2f} | Frame: {frame_count}")
                last_fps_print = current_time
            
            fps_start_time = current_time
            fps_frame_count = 0
        
        # YOLO with/without tracking
        if use_tracking:
            results = model.track(
                frame, 
                conf=CONF_THRESHOLD,
                persist=True,
                verbose=False
            )[0]
        else:
            results = model.predict(
                frame, 
                conf=CONF_THRESHOLD,
                verbose=False
            )[0]
        
        # Draw boxes with NMS (this draws ALL boxes)
        annotated_frame, cut_frame, defects_found = draw_boxes_with_cuts(
            frame, results, 
            apply_nms=True,
            iou_threshold=0.8
        )
        
        # Filter by size
        valid_defects = [
            d for d in defects_found 
            if d['area'] >= DEFECT_MINIMUM_SIZE
        ]

        has_objects = len(results.boxes) > 0 # type: ignore
        
        # Your loop logic for trigger
        for box in results.boxes:  # type: ignore
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            # Zone checks
            if (y1 > DETECTION_ZONE_START_Y and SOURCE_TYPE != 'image'):
                continue
            
            if (y1 < DETECTION_ZONE_END_Y and SOURCE_TYPE != 'image'):
                continue
            
            # ==========================================
            # FILTER valid_defects BY ZONE
            # ==========================================
            defects_in_zone = []
            
            for defect in valid_defects:
                defect_y = defect['bbox']['y_min']
                
                if SOURCE_TYPE == 'image':
                    defects_in_zone.append(defect)
                elif DETECTION_ZONE_END_Y <= defect_y <= DETECTION_ZONE_START_Y:
                    defects_in_zone.append(defect)
                else:
                    if frame_count % 60 == 0:
                        track_id = defect.get('track_id', 'N/A')
                        print(f"   🚫 Skip defect track {track_id}: y={defect_y:.1f}")
            
            if len(valid_defects) > len(defects_in_zone) and frame_count % 60 == 0:
                print(f"📊 Zone Filter: {len(defects_in_zone)} IN / {len(valid_defects) - len(defects_in_zone)} OUT")

            status = "FAIL" if len(defects_in_zone) > 0 else "PASS"

            should_save = False
            if SAVE_MODE == "defect_only":
                should_save = (status == "FAIL" and (current_time - last_save_time) >= save_interval)
            else:
                should_save = (
                    has_objects and
                    (current_time - last_save_time) >= save_interval
                )
            
            # DUPLICATE CHECK
            if should_save and status == "FAIL":
                should_skip, skip_reason = detector.should_skip(
                    defects_in_zone,
                    current_time,
                    SOURCE_TYPE
                )
                
                if should_skip:
                    last_save_time = current_time
                    
                    # 🔥 Redraw with IN-ZONE only for stream
                    stream_frame = redraw_boxes_for_defects(frame.copy(), defects_in_zone)
                    stream_frame = draw_fps_on_frame(stream_frame, current_fps)
                    
                    _, buffer = cv2.imencode(".jpg", stream_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    if result_queue.full():
                        try:
                            result_queue.get_nowait()
                        except:
                            pass
                    result_queue.put(buffer.tobytes())
                    
                    continue
            
            # ==========================================
            # SAVE LOGIC
            # ==========================================
            if should_save:
                
                if status == "FAIL":
                    track_ids = [d.get('track_id') for d in defects_in_zone if 'track_id' in d]
                    track_ids_str = str([tid for tid in track_ids if tid is not None])
                    
                    print(f"💾 SAVE FAIL: {len(defects_in_zone)} defect(s) IN ZONE, tracks: {track_ids_str} | FPS: {current_fps:.2f}")
                    
                    # Get original frame
                    original_frame = frame.copy()
                    
                    # 🔥 RE-DRAW annotated frame with IN-ZONE defects only
                    annotated_frame_clean = redraw_boxes_for_defects(original_frame, defects_in_zone)
                    
                    # Prepare paths
                    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
                    results_dir = os.path.join("captures", "results", date_folder)
                    os.makedirs(results_dir, exist_ok=True)
                    main_image_path = f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                    
                    # Save cut frame (redraw with IN-ZONE only)
                    cut_frame_clean = redraw_boxes_for_defects(original_frame, defects_in_zone)
                    cut_path = os.path.join(results_dir, f"{timestamp}_auto_cut.jpg")
                    cv2.imwrite(cut_path, cut_frame_clean, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    
                    # Save defect-only image
                    defect_only_frame = create_defect_only_image(original_frame, defects_in_zone)
                    defect_only_path = os.path.join(results_dir, f"{timestamp}_auto_defect_only.jpg")
                    cv2.imwrite(defect_only_path, defect_only_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    
                    # Save individual crops
                    defects_in_zone = save_individual_defects(
                        original_frame, 
                        defects_in_zone,
                        results_dir, 
                        timestamp
                    )
                    
                    # 🔥 Save with CLEAN annotated frame
                    handle_detection_result(
                        annotated_frame_clean,  # ← Clean version
                        False, True, "wood_defect",
                        timestamp,
                        len(defects_in_zone),
                        defects_in_zone
                    )
                    
                    # Webhook
                    if main_loop and ENABLE_WEBHOOK:
                        webhook_payload = {
                            "timestamp": datetime.datetime.now().isoformat(),
                            "image_path": main_image_path,
                            "image_cut_path": f"captures/results/{date_folder}/{timestamp}_auto_cut.jpg",
                            "total_defects": len(defects_in_zone),
                            "all_defects": defects_in_zone,
                            "status": "FAIL",
                            "capture_type": "auto",
                            "truck_id": current_truck_id,
                        }
                        
                        if WEBHOOK_PREVIEW_MODE:
                            preview_webhook(webhook_payload)
                        
                        try:
                            asyncio.run_coroutine_threadsafe(
                                send_webhook(webhook_payload),
                                main_loop
                            )
                            print(f"✅ Webhook sent ({len(defects_in_zone)} defects)")
                        except Exception as e:
                            print(f"❌ Webhook error: {e}")
                
                else:  # PASS
                    print(f"💾 SAVE PASS | FPS: {current_fps:.2f}")
                    
                    date_folder, timestamp = handle_detection_result(
                        annotated_frame,
                        False, True, "wood_pass",
                        "", 0, []
                    )
                    
                    main_image_path = f"captures/results/{date_folder}/{timestamp}_auto.jpg"
                    
                    if main_loop and ENABLE_WEBHOOK:
                        webhook_payload = {
                            "timestamp": datetime.datetime.now().isoformat(),
                            "image_path": main_image_path,
                            "image_cut_path": None,
                            "total_defects": 0,
                            "all_defects": [],
                            "status": "PASS",
                            "capture_type": "auto",
                            "truck_id": current_truck_id,
                        }
                        
                        if WEBHOOK_PREVIEW_MODE:
                            preview_webhook(webhook_payload)
                        
                        try:
                            asyncio.run_coroutine_threadsafe(
                                send_webhook(webhook_payload),
                                main_loop
                            )
                        except Exception as e:
                            print(f"❌ Webhook error: {e}")
                
                last_save_time = current_time
            
            # 🔥 Stream with IN-ZONE boxes only
            stream_frame = redraw_boxes_for_defects(frame.copy(), defects_in_zone)
            stream_frame = draw_fps_on_frame(stream_frame, current_fps)
            
            _, buffer = cv2.imencode(".jpg", stream_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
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
        if frame_queue.empty():
            return JSONResponse(
                content={"error": "No frame available from video"}, 
                status_code=500
            )
        frame = frame_queue.queue[0]
    else:  # camera
        print("📷 Capturing frame from camera...")
        cam = get_camera()
        with lock:
            frame = cam.grab_frame()
        
        if frame is None:
            return JSONResponse(
                content={"error": "Failed to capture frame from camera"}, 
                status_code=500
            )
    
    # ==========================================
    # 🔧 SKIP DETECTION - Just save raw frame
    # ==========================================
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    results_dir = os.path.join("captures", "results", date_folder)
    os.makedirs(results_dir, exist_ok=True)
    
    # Save main image
    main_image_path = f"captures/results/{date_folder}/{timestamp}_manual.jpg"
    cv2.imwrite(os.path.join(results_dir, f"{timestamp}_manual.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    
    # Save metadata JSON
    meta_path = os.path.join(results_dir, f"{timestamp}_manual.json")
    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": main_image_path,
        "total_defects": 0,
        "capture_type": "manual",
        "truck_id": current_truck_id,
        "all_defects": []
    }
    
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"✅ Saved: {main_image_path}")
    
    if ENABLE_WEBHOOK:
        webhook_payload = {
            "timestamp": datetime.datetime.now().isoformat(),
            "image_path": main_image_path,
            "image_cut_path": main_image_path,  # Same as main (no cut for manual)
            "total_defects": 0,
            "all_defects": [],  # ✅ EMPTY - cuma gambar aja
            "status": "FAIL",   # Manual capture = PASS
            "capture_type": "manual",
            "truck_id": current_truck_id,
        }
        
        print("📦 Webhook payload prepared:")
        print(json.dumps(webhook_payload, indent=2, default=str))
        
        if WEBHOOK_PREVIEW_MODE:
            preview_webhook(webhook_payload)
        
        # ==========================================
        # 🔧 SYNCHRONOUS WEBHOOK CALL
        # ==========================================
        try:
            import httpx
            
            url = f"{BACKEND_URL}{BACKEND_API_VER}/webhooks/wood-quality-controls"
            headers = {
                "Content-Type": "application/json",
                "x-webhook-secret": WEBHOOK_SECRET
            }
            
            print(f"📡 Sending webhook to: {url}")
            
            with httpx.Client(timeout=10.0) as client:
                response = client.post(url, json=webhook_payload, headers=headers)
                
                print(f"✅ Webhook response: {response.status_code}")
                print(f"📄 Response body: {response.text}")
                
                if response.status_code >= 400:
                    print(f"❌ Webhook failed: {response.status_code}")
        
        except Exception as e:
            print(f"❌ Webhook error: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("⚠️ Webhook disabled (ENABLE_WEBHOOK=false)")
    
    # ==========================================
    # RESPONSE
    # ==========================================
    return JSONResponse(content={
        "message": "Manual capture successful (no detection)",
        "timestamp": timestamp,
        "image_path": main_image_path,
        "total_defects": 0,
        "webhook_sent": ENABLE_WEBHOOK
    })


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