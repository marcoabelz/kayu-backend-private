import asyncio
import datetime
import json
import os

import cv2

from app_config import ENABLE_WEBHOOK, current_truck_id, event_queue, main_loop
from helpers.webhook import send_webhook


def save_result(
        annotated_frame, 
        # defect_class,  # Changed from 'prediction' 
        # confidence, 
        # severity,  # Changed from 'ripeness_status'
        truck_id=None, 
        bounding_box=None,
        manual_capture=False,
        save_image=True,
        json_suffix="",
        timestamp="",
        total_defects=1,  # NEW: Total defects count
        all_defects=None  # NEW: List of all defects
    ):
    """
    Save detection result for wood defect
    Modified from palm oil version to work with wood defects
    """
    
    date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
    results_dir = os.path.join("captures", "results", date_folder)
    os.makedirs(results_dir, exist_ok=True)

    if not timestamp:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    
    suffix = "manual" if manual_capture else "auto"

    img_path = os.path.join(results_dir, f"{timestamp}_{suffix}.jpg")
    
    if json_suffix:
        meta_path = os.path.join(results_dir, f"{timestamp}_{suffix}_{json_suffix}.json")
    else:
        meta_path = os.path.join(results_dir, f"{timestamp}_{suffix}.json")
    
    # Save image
    if save_image:
        cv2.imwrite(img_path, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    else:
        img_path = None
    
    # Create metadata
    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": img_path,
        # "primary_defect": defect_class,
        # "confidence": round(confidence, 2),
        # "severity": severity,
        "total_defects": total_defects,  # Total count
        "capture_type": suffix,
        "truck_id": truck_id,
        "bounding_box": bounding_box,
    }
    
    # Add all_defects if provided
    if all_defects is not None:
        # Set image_path for each defect
        for defect in all_defects:
            defect['image_path'] = img_path
        meta["all_defects"] = all_defects
    
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # If HIGH or MEDIUM severity, also save to errors folder
    # if severity in ["HIGH", "MEDIUM"]:
    #     errors_dir = os.path.join("captures", "errors", date_folder)
    #     os.makedirs(errors_dir, exist_ok=True)
    #     err_img_path = os.path.join(errors_dir, f"{timestamp}_{suffix}.jpg")
    #     err_meta_path = os.path.join(errors_dir, f"{timestamp}_{suffix}.json")
        
    #     if save_image:
    #         cv2.imwrite(err_img_path, annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        
    #     with open(err_meta_path, "w") as ef:
    #         json.dump(meta, ef, indent=2)

    return date_folder, timestamp


def handle_detection_result(
    annotated_frame,
    # defect_class,  # Changed from final_label
    # confidence,  # Changed from ripeness_confidence
    # severity,  # Changed from ripeness_status
    # bounding_box,
    manual_capture=False,
    save_image=True,
    json_suffix="",
    timestamp="",
    total_defects=1,  # NEW: Total defects count
    all_defects=None  # NEW: List of all defects
):
    """
    Handle wood defect detection result
    - Save image & metadata
    - Push to event queue for websocket
    - Send webhook if enabled
    """
    
    # print(f"💾 Saving detection: {defect_class} ({confidence:.2f}) - {severity} - Total: {total_defects}")

    date_folder, timestamp = save_result(
        annotated_frame,
        # defect_class,
        # confidence,
        # severity,
        truck_id=current_truck_id,
        # bounding_box=bounding_box,
        manual_capture=manual_capture,
        save_image=save_image,
        json_suffix=json_suffix, 
        timestamp=timestamp,
        total_defects=total_defects,
        all_defects=all_defects
    )

    # Determine status for display
    # if severity == "HIGH":
    #     status = "CRITICAL"
    # elif severity == "MEDIUM":
    #     status = "WARNING"
    # else:
    #     status = "INFO"

    # Event untuk frontend (WebSocket)
    event_data = {
        "id": timestamp,
        # "status": status,
        # "severity": severity,
        # "confidence": round(confidence, 2),
        "total_defects": total_defects,
        # "title": f"{defect_class} Detected",
        # "description": f"{defect_class} ({severity}) - {total_defects} defect(s), conf={confidence:.2f}, truck={current_truck_id}",
        "timestamp": datetime.datetime.now().isoformat(),
        "image_url": f"captures/results/{date_folder}/{timestamp}_{'manual' if manual_capture else 'auto'}.jpg",
        "capture_type": "manual" if manual_capture else "auto",
        "truck_id": current_truck_id,
        # "bounding_box": bounding_box,
        # "defect_class": defect_class,
    }
    
    event_queue.put(event_data)

    # Webhook payload
    webhook_payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": f"captures/results/{date_folder}/{timestamp}_{'manual' if manual_capture else 'auto'}.jpg",
        # "primary_defect": defect_class,
        # "confidence": round(confidence, 2),
        # "severity": severity,
        # "status": status,
        "capture_type": "manual" if manual_capture else "auto",
        "truck_id": current_truck_id,
        # "bounding_box": bounding_box,
    }
    
    # Send webhook if enabled
    if ENABLE_WEBHOOK and main_loop:
        print("📡 Sending webhook...")
        asyncio.run_coroutine_threadsafe(
            send_webhook(webhook_payload),
            main_loop,
        )

    return date_folder, timestamp