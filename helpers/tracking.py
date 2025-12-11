import time
from collections import defaultdict

import numpy as np

from app_config import IOU_THRESHOLD

# =====================================================
# TRACKING STATE
# =====================================================
tracked_objects = {}
track_history = defaultdict(list)
last_frame_time = time.time()

# Store last saved track IDs
last_saved_tracks = []
last_saved_time = 0.0


# =====================================================
# NMS - Non-Maximum Suppression
# =====================================================
def calculate_iou(bbox1, bbox2):
    """Calculate Intersection over Union between two bboxes"""
    x1_min = bbox1['x_min']
    y1_min = bbox1['y_min']
    x1_max = bbox1['x_max']
    y1_max = bbox1['y_max']
    
    x2_min = bbox2['x_min']
    y2_min = bbox2['y_min']
    x2_max = bbox2['x_max']
    y2_max = bbox2['y_max']
    
    # Intersection
    x_left = max(x1_min, x2_min)
    y_top = max(y1_min, y2_min)
    x_right = min(x1_max, x2_max)
    y_bottom = min(y1_max, y2_max)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection = (x_right - x_left) * (y_bottom - y_top)
    
    # Areas
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    
    # Union
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def remove_overlapping_boxes(defects, iou_threshold=IOU_THRESHOLD):
    """
    Remove overlapping bounding boxes using NMS
    Keep only the box with highest confidence
    
    Args:
        defects: List of defect dictionaries
        iou_threshold: IoU threshold for overlap (default 0.8)
    
    Returns:
        Filtered list of defects
    """
    if len(defects) <= 1:
        return defects
    
    # Sort by confidence (descending)
    sorted_defects = sorted(defects, key=lambda x: x['confidence'], reverse=True)
    
    keep = []
    skip_indices = set()
    
    for i, defect1 in enumerate(sorted_defects):
        if i in skip_indices:
            continue
        
        # Keep this box
        keep.append(defect1)
        
        # Check against all remaining boxes
        for j in range(i + 1, len(sorted_defects)):
            if j in skip_indices:
                continue
            
            defect2 = sorted_defects[j]
            
            # Calculate IoU
            iou = calculate_iou(defect1['bbox'], defect2['bbox'])
            
            # If overlap > threshold, skip the lower confidence box
            if iou > iou_threshold:
                print(f"⚠️  NMS: Removing track {defect2.get('track_id', '?')} "
                      f"(conf={defect2['confidence']:.2f}, IoU={iou:.2f}) - "
                      f"Overlaps with track {defect1.get('track_id', '?')} "
                      f"(conf={defect1['confidence']:.2f})")
                skip_indices.add(j)
    
    return keep