"""
Unified duplicate detection system
Supports IMAGE (static), VIDEO (conveyor), CAMERA (real conveyor)
"""

import hashlib
import time
from typing import List, Optional, Set, Tuple

import numpy as np


class DuplicateDetector:
    """
    Detect duplicate detections across different sources
    
    Strategies:
    - IMAGE: Save once only
    - VIDEO/CAMERA: Track ID-based (for moving objects on conveyor)
    """
    
    def __init__(self, cooldown: float = 3.0):
        self.cooldown = cooldown
        
        # For IMAGE source: track if already saved
        self.image_source_saved = False
        
        # For VIDEO/CAMERA: track saved track_ids
        # Format: {track_id: last_save_timestamp}
        self.saved_track_ids = {}
        
        # Track saved positions (fallback for objects without track_id)
        # Format: {position_fingerprint: last_save_timestamp}
        self.saved_positions = {}
    
    def reset_image_source(self):
        """Reset image source flag (call when changing image)"""
        self.image_source_saved = False
    
    def reset_all(self):
        """Reset all tracking (for testing)"""
        self.image_source_saved = False
        self.saved_track_ids.clear()
        self.saved_positions.clear()
    
    def should_skip(
        self, 
        defects: List[dict], 
        current_time: float,
        source_type: str
    ) -> Tuple[bool, str]:
        """
        Check if current detection should be skipped
        
        Args:
            defects: List of defect dicts with bbox and track_id info
            current_time: Current timestamp
            source_type: "image", "video", or "camera"
        
        Returns:
            (should_skip, reason)
        """
        
        # Clean old entries
        self._cleanup_old_entries(current_time)
        
        # ==========================================
        # IMAGE SOURCE: Save once only
        # ==========================================
        if source_type == "image":
            if self.image_source_saved:
                return True, "Image already saved once"
            else:
                self.image_source_saved = True
                return False, ""
        
        # ==========================================
        # VIDEO/CAMERA SOURCE: Track-based
        # ==========================================
        
        # Extract track_ids from defects
        track_ids = self._extract_track_ids(defects)
        
        if len(track_ids) == 0:
            # No track_ids available - fallback to position-based
            return self._check_position_based(defects, current_time)
        
        # Check if any track_id was saved recently
        for track_id in track_ids:
            if track_id in self.saved_track_ids:
                last_save = self.saved_track_ids[track_id]
                time_diff = current_time - last_save
                
                if time_diff < self.cooldown:
                    return True, f"Track {track_id} saved {time_diff:.1f}s ago"
        
        # Not a duplicate - record all track_ids
        for track_id in track_ids:
            self.saved_track_ids[track_id] = current_time
        
        return False, ""
    
    def _extract_track_ids(self, defects: List[dict]) -> Set[int]:
        """Extract unique track_ids from defects"""
        track_ids = set()
        
        for defect in defects:
            if 'track_id' in defect and defect['track_id'] is not None:
                track_ids.add(defect['track_id'])
        
        return track_ids
    
    def _check_position_based(
        self, 
        defects: List[dict], 
        current_time: float
    ) -> Tuple[bool, str]:
        """
        Fallback: position-based duplicate detection
        Used when track_ids are not available
        """
        
        # Generate position fingerprint
        fingerprint = self._generate_position_fingerprint(defects)
        
        # Check if this position was saved recently
        if fingerprint in self.saved_positions:
            last_save = self.saved_positions[fingerprint]
            time_diff = current_time - last_save
            
            if time_diff < self.cooldown:
                return True, f"Same position saved {time_diff:.1f}s ago"
        
        # Not a duplicate - record position
        self.saved_positions[fingerprint] = current_time
        return False, ""
    
    def _generate_position_fingerprint(self, defects: List[dict]) -> str:
        """
        Generate fingerprint based on defect positions
        Used as fallback when track_ids not available
        """
        if not defects:
            return "empty"
        
        # Sort defects by position
        sorted_defects = sorted(
            defects, 
            key=lambda d: (d['bbox']['x_min'], d['bbox']['y_min'])
        )
        
        # Create fingerprint
        parts = []
        for defect in sorted_defects:
            bbox = defect['bbox']
            x_center = int((bbox['x_min'] + bbox['x_max']) / 2)
            y_center = int((bbox['y_min'] + bbox['y_max']) / 2)
            
            # Round to 50px tolerance
            x_bucket = x_center // 50
            y_bucket = y_center // 50
            
            parts.append(f"{defect['class']}:{x_bucket},{y_bucket}")
        
        fingerprint_str = "|".join(parts)
        return hashlib.md5(fingerprint_str.encode()).hexdigest()
    
    def _cleanup_old_entries(self, current_time: float):
        """Remove entries older than cooldown period"""
        cutoff_time = current_time - (self.cooldown * 2)  # Keep 2x cooldown for safety
        
        # Clean track_ids
        expired_tracks = [
            tid for tid, ts in self.saved_track_ids.items() 
            if ts < cutoff_time
        ]
        for tid in expired_tracks:
            del self.saved_track_ids[tid]
        
        # Clean positions
        expired_positions = [
            fp for fp, ts in self.saved_positions.items() 
            if ts < cutoff_time
        ]
        for fp in expired_positions:
            del self.saved_positions[fp]
    
    def get_stats(self) -> dict:
        """Get detector statistics"""
        return {
            "image_source_saved": self.image_source_saved,
            "tracked_ids_count": len(self.saved_track_ids),
            "tracked_positions_count": len(self.saved_positions),
            "tracked_ids": list(self.saved_track_ids.keys()),
        }


# Global instance
_detector = None

def get_detector() -> DuplicateDetector:
    """Get global duplicate detector instance"""
    global _detector
    if _detector is None:
        from app_config import DUPLICATE_COOLDOWN
        _detector = DuplicateDetector(cooldown=DUPLICATE_COOLDOWN)
    return _detector


def reset_detector():
    """Reset detector (useful for testing)"""
    global _detector
    if _detector:
        _detector.reset_all()