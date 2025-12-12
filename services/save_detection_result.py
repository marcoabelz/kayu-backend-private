import asyncio
import datetime
import json
import os

import cv2
import numpy as np

from app_config import (ENABLE_WEBHOOK, HORIZONTAL_DEFECT, VERTICAL_DEFECT,
                        current_truck_id, event_queue, main_loop)
from helpers.webhook import send_webhook
from services.bounding_box import expand_bbox_life_eye


def save_result(
        annotated_frame, 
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
        "total_defects": total_defects,  # Total count
        "capture_type": suffix,
        "truck_id": truck_id,
        "bounding_box": bounding_box,
    }
    
    # Add all_defects if provided
    if all_defects is not None:
        # Set image_path for each defect
        # for defect in all_defects:
            # defect['image_path'] = img_path
        meta["all_defects"] = all_defects
    
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return date_folder, timestamp


def handle_detection_result(
    annotated_frame,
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
    print(f"ALL DEFECTS : {all_defects}")
    

    date_folder, timestamp = save_result(
        annotated_frame,
        truck_id=current_truck_id,
        manual_capture=manual_capture,
        save_image=save_image,
        json_suffix=json_suffix, 
        timestamp=timestamp,
        total_defects=total_defects,
        all_defects=all_defects
    )

    # Event untuk frontend (WebSocket)
    event_data = {
        "id": timestamp,
        "total_defects": total_defects,
        "timestamp": datetime.datetime.now().isoformat(),
        "image_url": f"captures/results/{date_folder}/{timestamp}_{'manual' if manual_capture else 'auto'}.jpg",
        "capture_type": "manual" if manual_capture else "auto",
        "truck_id": current_truck_id,
    }
    
    event_queue.put(event_data)

    # Webhook payload
    webhook_payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "image_path": f"captures/results/{date_folder}/{timestamp}_{'manual' if manual_capture else 'auto'}.jpg",
        "capture_type": "manual" if manual_capture else "auto",
        "truck_id": current_truck_id,
    }
    
    # Send webhook if enabled
    if ENABLE_WEBHOOK and main_loop:
        print("📡 Sending webhook...")
        asyncio.run_coroutine_threadsafe(
            send_webhook(webhook_payload),
            main_loop,
        )

    return date_folder, timestamp

# Save image only covered in bounding box area
# def save_individual_defects(original_frame, defects_list, results_dir, timestamp):
#     """
#     Save cropped image for each defect
#     Returns updated defects_list with individual image paths
#     """
#     if len(defects_list) == 0:
#         return defects_list
    
#     H, W = original_frame.shape[:2]
#     updated_defects = []
    
#     for idx, defect in enumerate(defects_list, start=1):
#         bbox = defect['bbox']
#         x1, y1, x2, y2 = bbox['x_min'], bbox['y_min'], bbox['x_max'], bbox['y_max']

#         # ➤ NEW: width full, height based on bbox (with padding)
#         pad_y = int((y2 - y1) * 0.1)

#         y1_crop = max(0, y1 - pad_y)
#         y2_crop = min(H, y2 + pad_y)
#         x1_crop = x1 - pad_x
#         x2_crop = x2 + pad_x


#         # Crop image horizontally full
#         defect_crop = original_frame[y1_crop:y2_crop, x1_crop:x2_crop]

#         # Save file
#         defect_class = defect['class'].lower().replace(' ', '_')
#         defect_filename = f"{timestamp}_auto_defect_{idx}_{defect_class}.jpg"
#         defect_path = os.path.join(results_dir, defect_filename)
        
#         cv2.imwrite(defect_path, defect_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        
#         # Update defect info
#         defect_copy = defect.copy()
#         defect_copy['image_path'] = f"captures/results/{os.path.basename(results_dir)}/{defect_filename}"
#         defect_copy['crop_coords'] = {
#             'x_min': x1_crop,
#             'y_min': y1_crop,
#             'x_max': x2_crop,
#             'y_max': y2_crop
#         }
        
#         updated_defects.append(defect_copy)

#     return updated_defects


def save_individual_defects(original_frame, defects_list, results_dir, timestamp):
    """
    Save cropped image for each defect
    Returns updated defects_list with individual image paths
    """
    if len(defects_list) == 0:
        return defects_list
    
    H, W = original_frame.shape[:2]
    updated_defects = []
    
    for idx, defect in enumerate(defects_list, start=1):
        bbox = defect['bbox']
        x1, y1, x2, y2 = bbox['x_min'], bbox['y_min'], bbox['x_max'], bbox['y_max']
        label = defect['class']
        
        # Padding 10% secara vertikal
        pad_y = int((y2 - y1) * 0.1)

        # Tentukan apakah horizontal / vertical
        is_horizontal = any(label.lower() == h.lower() for h in HORIZONTAL_DEFECT)
        is_vertical   = any(label.lower() == v.lower() for v in VERTICAL_DEFECT)

        # =============================
        #   CROP MODE MIRIP DEFECT ONLY
        # =============================
        if is_horizontal:
            # FULL WIDTH — height from bbox
            x1_crop = 0
            x2_crop = W
            y1_crop = max(0, y1 - pad_y)
            y2_crop = min(H, y2 + pad_y)

        elif is_vertical:
            # FULL HEIGHT — width from bbox
            x1_crop = max(0, x1 - pad_y)
            x2_crop = min(W, x2 + pad_y)
            y1_crop = 0
            y2_crop = H

        else:
            # Default: normal crop
            pad_x = int((x2 - x1) * 0.1)
            pad_y = int((y2 - y1) * 0.1)
            x1_crop = max(0, x1 - pad_x)
            y1_crop = max(0, y1 - pad_y)
            x2_crop = min(W, x2 + pad_x)
            y2_crop = min(H, y2 + pad_y)

        # Perform crop
        defect_crop = original_frame[y1_crop:y2_crop, x1_crop:x2_crop]

        # Save
        defect_class = defect['class'].lower().replace(' ', '_')
        defect_filename = f"{timestamp}_auto_defect_{idx}_{defect_class}.jpg"
        defect_path = os.path.join(results_dir, defect_filename)
        cv2.imwrite(defect_path, defect_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        # Update metadata
        defect_copy = defect.copy()
        defect_copy['image_path'] = f"captures/results/{os.path.basename(results_dir)}/{defect_filename}"
        defect_copy['crop_coords'] = {
            'x_min': x1_crop,
            'y_min': y1_crop,
            'x_max': x2_crop,
            'y_max': y2_crop
        }

        updated_defects.append(defect_copy)

    return updated_defects



def create_defect_only_image(original_frame, defects_list):
    """
    Create image showing only defect bands (like img_keep from reference)
    Non-defect areas are black
    """
    H, W = original_frame.shape[:2]
    img_keep = np.zeros_like(original_frame)
    
    for defect in defects_list:
        bbox = defect['bbox']
        x1, y1, x2, y2 = bbox['x_min'], bbox['y_min'], bbox['x_max'], bbox['y_max']
        label = defect['class']
        
        # Expand Life Eye bbox
        if label.lower() == "life eye":
            x1, y1, x2, y2 = expand_bbox_life_eye((x1, y1, x2, y2), H, W)
        
        # Clamp coordinates
        x1 = max(0, min(x1 + 50, W))
        x2 = max(0, min(x2 + 50, W))
        y1 = max(0, min(y1 + 50, H))
        y2 = max(0, min(y2 + 50, H))
        
        # Check if horizontal or vertical defect
        is_horizontal = any(label.lower() == h.lower() for h in HORIZONTAL_DEFECT)
        is_vertical = any(label.lower() == v.lower() for v in VERTICAL_DEFECT)
        
        if is_horizontal and y1 < y2:
            # Keep only horizontal band
            img_keep[y1:y2, :, :] = original_frame[y1:y2, :, :]
        elif is_vertical and x1 < x2:
            # Keep only vertical band
            img_keep[:, x1:x2, :] = original_frame[:, x1:x2, :]
    
    return img_keep