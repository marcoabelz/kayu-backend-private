import time
from collections import defaultdict

import numpy as np

from app_config import (IOU_THRESHOLD, MOVEMENT_THRESHOLD, SAVE_COOLDOWN,
                        TRACK_PERSISTENCE_TIME)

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


# =====================================================
# DUPLICATE PREVENTION
# =====================================================
def are_tracks_same(track_ids1, track_ids2):
    """Check if two track_id lists are identical"""
    if len(track_ids1) != len(track_ids2):
        return False
    
    # Sort and compare
    sorted1 = sorted(track_ids1)
    sorted2 = sorted(track_ids2)
    
    return sorted1 == sorted2


def should_skip_duplicate(track_ids, current_time, cooldown=3.0):
    """
    Check if track_ids are duplicate of last save
    Returns: (should_skip, reason)
    """
    global last_saved_tracks, last_saved_time
    
    # Rule 1: Skip if no track IDs (not yet tracked)
    if len(track_ids) == 0:
        return True, "No track IDs assigned yet"
    
    # Rule 2: Check if same as last save
    time_since_last = current_time - last_saved_time
    
    if time_since_last < cooldown:
        if are_tracks_same(track_ids, last_saved_tracks):
            return True, f"Same tracks as last save {time_since_last:.1f}s ago"
    
    return False, None


def update_last_saved_tracks(track_ids, current_time):
    """Update the last saved track IDs"""
    global last_saved_tracks, last_saved_time
    last_saved_tracks = track_ids.copy()
    last_saved_time = current_time


# =====================================================
# OBJECT TRACKING
# =====================================================
def is_same_object(track_id, current_bbox, current_time):
    """Check if tracked object should be saved"""
    global last_frame_time
    last_frame_time = current_time
    
    if track_id not in tracked_objects:
        tracked_objects[track_id] = {
            "first_seen": current_time,
            "last_seen": current_time,
            "last_saved": current_time,
            "saved_count": 1,
            "last_bbox": current_bbox
        }
        return False, True
    
    obj_data = tracked_objects[track_id]
    obj_data["last_seen"] = current_time
    
    time_since_save = current_time - obj_data["last_saved"]
    if time_since_save < SAVE_COOLDOWN:
        return True, False
    
    last_bbox = obj_data["last_bbox"]
    x1_old, y1_old, x2_old, y2_old = last_bbox
    x1_new, y1_new, x2_new, y2_new = current_bbox
    
    center_old = ((x1_old + x2_old) / 2, (y1_old + y2_old) / 2)
    center_new = ((x1_new + x2_new) / 2, (y1_new + y2_new) / 2)
    
    movement = np.sqrt((center_new[0] - center_old[0])**2 + 
                      (center_new[1] - center_old[1])**2)
    
    obj_data["last_bbox"] = current_bbox
    
    if movement > MOVEMENT_THRESHOLD:
        obj_data["last_saved"] = current_time
        obj_data["saved_count"] += 1
        return False, True
    
    return True, False


def cleanup_old_tracks(current_time):
    """Smart cleanup"""
    global last_frame_time
    
    time_since_last_frame = current_time - last_frame_time
    is_video_paused = time_since_last_frame > 2.0
    
    if is_video_paused:
        to_remove = [
            tid for tid, data in tracked_objects.items()
            if (current_time - data.get("last_seen", 0)) > 2.0
        ]
        
        if to_remove:
            for track_id in to_remove:
                del tracked_objects[track_id]
                if track_id in track_history:
                    del track_history[track_id]
            print(f"🧹 AGGRESSIVE CLEANUP: Removed {len(to_remove)} tracks")
    else:
        to_remove = [
            tid for tid, data in tracked_objects.items()
            if (current_time - data.get("last_seen", 0)) > TRACK_PERSISTENCE_TIME
        ]
        
        if to_remove:
            for track_id in to_remove:
                del tracked_objects[track_id]
                if track_id in track_history:
                    del track_history[track_id]
            print(f"🧹 Cleaned {len(to_remove)} old tracks")


def reset_all_tracks():
    """Force reset all tracks"""
    global tracked_objects, track_history, last_saved_tracks, last_saved_time
    
    count = len(tracked_objects)
    tracked_objects.clear()
    track_history.clear()
    last_saved_tracks = []
    last_saved_time = 0.0
    
    if count > 0:
        print(f"🔄 RESET: Cleared {count} tracks")
        