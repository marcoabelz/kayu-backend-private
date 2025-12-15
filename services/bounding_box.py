

import cv2
import numpy as np

from app_config import (BORDER_THICKNESS, CLASS_NAMES, DEFECT_COLORS,
                        DEFECT_SEVERITY, FONT_SCALE, FONT_THICKNESS,
                        HORIZONTAL_DEFECT, VERTICAL_DEFECT)
from helpers.tracking import remove_overlapping_boxes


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

def get_defect_color(label):
    """Get color for defect type from config"""
    return DEFECT_COLORS.get(label.lower(), (0, 255, 0))


def get_defect_severity(label):
    """Get severity level for defect type from config"""
    return DEFECT_SEVERITY.get(label.lower(), "UNKNOWN")

def expand_bbox_life_eye(box, img_h, img_w):
    """Expand bounding box khusus untuk Life Eye (25% up, 60% down)"""
    x1, y1, x2, y2 = map(int, box)
    h = y2 - y1

    extra_up = int(0.25 * h)   # 25% ke atas
    extra_down = int(0.60 * h)   # 60% ke bawah

    y1_new = max(0, y1 - extra_up)
    y2_new = min(img_h, y2 + extra_down)

    return x1, y1_new, x2, y2_new

def draw_boxes_with_cuts(frame, results, apply_nms=True, iou_threshold=0.8):
    """Draw boxes with Track IDs - with optional NMS"""
    
    H, W = frame.shape[:2]
    annotated = frame.copy()
    cut_frame = frame.copy()
    defects_list = []
    
    if results.boxes is None or len(results.boxes) == 0:
        return annotated, cut_frame, defects_list
    
    # Get track IDs
    track_ids = None
    if hasattr(results.boxes, 'id') and results.boxes.id is not None:
        track_ids = results.boxes.id.cpu().numpy().astype(int)
    
    # ==========================================
    # 🔧 STEP 1: Convert boxes to defects_list first
    # ==========================================
    raw_defects = []
    for i, box in enumerate(results.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        
        if cls_id >= len(CLASS_NAMES):
            continue
            
        label = CLASS_NAMES[cls_id]
        score = float(box.conf[0])
        defect_area = (x2 - x1) * (y2 - y1)
        
        # Get track ID
        track_id = None
        if track_ids is not None and i < len(track_ids):
            track_id = int(track_ids[i])
        
        defect_data = {
            "class": label,
            "confidence": score,
            "severity": get_defect_severity(label),
            "bbox": {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2},
            "area": defect_area,
            "track_id": track_id,
            "color": get_defect_color(label)
        }
        raw_defects.append(defect_data)
    
    # ==========================================
    # 🔧 STEP 2: Apply NMS BEFORE drawing
    # ==========================================
    if apply_nms and len(raw_defects) > 1:
        before_count = len(raw_defects)
        filtered_defects = remove_overlapping_boxes(raw_defects, iou_threshold=iou_threshold)
        removed_count = before_count - len(filtered_defects)
        
        if removed_count > 0:
            removed_ids = [d.get('track_id') for d in raw_defects if d not in filtered_defects]
            print(f"🎨 Visual NMS: Removed {removed_count} overlapping boxes (IDs: {removed_ids})")
    else:
        filtered_defects = raw_defects
    
    # ==========================================
    # 🔧 STEP 3: Draw only filtered defects
    # ==========================================
    for defect in filtered_defects:
        bbox = defect['bbox']
        x1, y1, x2, y2 = bbox['x_min'], bbox['y_min'], bbox['x_max'], bbox['y_max']
        
        label = defect['class']
        score = defect['confidence']
        color = defect['color']
        track_id = defect.get('track_id')
        
        # Draw box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, BORDER_THICKNESS)
        
        # Text with Track ID
        # text = f"ID: {track_id} - {label} ({score:.2f})" #Testing
        text = f"{label}"
        
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
        cv2.putText(annotated, text, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, FONT_THICKNESS)
        
        # Apply cuts
        label_lower = label.lower()
        if label_lower == "life eye":
            box_to_use = expand_bbox_life_eye((x1, y1, x2, y2), H, W)
        else:
            box_to_use = (x1, y1, x2, y2)
        
        is_horizontal = any(label_lower == h.lower() for h in HORIZONTAL_DEFECT)
        is_vertical = any(label_lower == v.lower() for v in VERTICAL_DEFECT)
        
        if is_horizontal:
            cut_frame = apply_black_cut(cut_frame, box_to_use, "horizontal")
        elif is_vertical:
            cut_frame = apply_black_cut(cut_frame, box_to_use, "vertical")
        
        # Add to final list (without 'color' field for payload)
        defect_copy = {k: v for k, v in defect.items() if k != 'color'}
        defect_copy['image_path'] = None  # Will be set later
        defects_list.append(defect_copy)
    
    return annotated, cut_frame, defects_list
