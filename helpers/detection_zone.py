"""
Detection Zone Manager
Prevents saving partial objects by checking if object is in valid detection zone
"""

from typing import List, Tuple

import cv2


class DetectionZone:
    """
    Manage detection zone for valid object capture
    """
    
    def __init__(
        self,
        x_start: float = 0.0,
        x_end: float = 1.0,
        y_start: float = 0.3,
        y_end: float = 0.7,
        check_mode: str = "top_edge"
    ):
        """
        Args:
            x_start: Start X position (0.0 - 1.0, percentage of frame width)
            x_end: End X position (0.0 - 1.0)
            y_start: Start Y position (0.0 - 1.0, percentage of frame height)
            y_end: End Y position (0.0 - 1.0)
            check_mode: Detection mode - "center", "top_edge", "bottom_edge", "full"
        """
        self.x_start = x_start
        self.x_end = x_end
        self.y_start = y_start
        self.y_end = y_end
        self.check_mode = check_mode
        
        print(f"🎯 DetectionZone initialized:")
        print(f"   Mode: {self.check_mode}")
        print(f"   X: {self.x_start:.2f} - {self.x_end:.2f}")
        print(f"   Y: {self.y_start:.2f} - {self.y_end:.2f}")
    
    def is_in_zone(
        self, 
        bbox: dict,
        frame_width: int,
        frame_height: int,
        threshold: float = 0.5
    ) -> bool:
        """
        Check if bbox is in detection zone based on check_mode
        
        Args:
            bbox: Bounding box dict with x_min, y_min, x_max, y_max
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            threshold: Unused for edge detection
        
        Returns:
            True if object is in valid detection zone
        """
        
        # Calculate zone boundaries in pixels
        zone_x_start = int(frame_width * self.x_start)
        zone_x_end = int(frame_width * self.x_end)
        zone_y_start = int(frame_height * self.y_start)
        zone_y_end = int(frame_height * self.y_end)
        
        # Different check modes
        if self.check_mode == "top_edge":
            # For bottom→top conveyor: check if TOP EDGE is in zone
            top_edge_y = bbox['y_min']
            bbox_center_x = (bbox['x_min'] + bbox['x_max']) / 2
            
            in_x = zone_x_start <= bbox_center_x <= zone_x_end
            in_y = zone_y_start <= top_edge_y <= zone_y_end
            
            return in_x and in_y
        
        elif self.check_mode == "bottom_edge":
            # For top→bottom conveyor: check if BOTTOM EDGE is in zone
            bottom_edge_y = bbox['y_max']
            bbox_center_x = (bbox['x_min'] + bbox['x_max']) / 2
            
            in_x = zone_x_start <= bbox_center_x <= zone_x_end
            in_y = zone_y_start <= bottom_edge_y <= zone_y_end
            
            return in_x and in_y
        
        elif self.check_mode == "center":
            # Check if CENTER is in zone
            bbox_center_x = (bbox['x_min'] + bbox['x_max']) / 2
            bbox_center_y = (bbox['y_min'] + bbox['y_max']) / 2
            
            in_x = zone_x_start <= bbox_center_x <= zone_x_end
            in_y = zone_y_start <= bbox_center_y <= zone_y_end
            
            return in_x and in_y
        
        elif self.check_mode == "full":
            # Check if ENTIRE bbox is in zone
            fully_in_x = (bbox['x_min'] >= zone_x_start and bbox['x_max'] <= zone_x_end)
            fully_in_y = (bbox['y_min'] >= zone_y_start and bbox['y_max'] <= zone_y_end)
            
            return fully_in_x and fully_in_y
        
        else:
            # Default: center mode
            bbox_center_x = (bbox['x_min'] + bbox['x_max']) / 2
            bbox_center_y = (bbox['y_min'] + bbox['y_max']) / 2
            
            in_x = zone_x_start <= bbox_center_x <= zone_x_end
            in_y = zone_y_start <= bbox_center_y <= zone_y_end
            
            return in_x and in_y
    
    def filter_defects_in_zone(
        self,
        defects: List[dict],
        frame_width: int,
        frame_height: int
    ) -> Tuple[List[dict], List[dict]]:
        """
        Filter defects into in-zone and out-of-zone
        
        Returns:
            (defects_in_zone, defects_out_of_zone)
        """
        in_zone = []
        out_of_zone = []
        
        for defect in defects:
            is_in = self.is_in_zone(defect['bbox'], frame_width, frame_height)
            
            if is_in:
                in_zone.append(defect)
            else:
                out_of_zone.append(defect)
        
        return in_zone, out_of_zone
    
    def draw_zone(
        self,
        frame,
        color=(0, 255, 255),  # Yellow
        thickness=3
    ):
        """
        Draw detection zone on frame for visualization
        
        Args:
            frame: OpenCV frame (numpy array)
            color: BGR color tuple
            thickness: Line thickness
        
        Returns:
            Frame with zone drawn
        """
        h, w = frame.shape[:2]
        
        # Calculate zone boundaries
        x_start = int(w * self.x_start)
        x_end = int(w * self.x_end)
        y_start = int(h * self.y_start)
        y_end = int(h * self.y_end)
        
        # Draw main zone rectangle
        cv2.rectangle(
            frame,
            (x_start, y_start),
            (x_end, y_end),
            color,
            thickness
        )
        
        # Draw mode-specific trigger line
        if self.check_mode == "top_edge":
            # Draw RED trigger line at zone start (for bottom→top conveyor)
            cv2.line(
                frame,
                (x_start, y_start),
                (x_end, y_start),
                (0, 0, 255),  # Red
                thickness + 2
            )
            
            # Draw arrow
            arrow_x = w // 2
            cv2.arrowedLine(
                frame,
                (arrow_x, y_start - 40),
                (arrow_x, y_start - 10),
                (0, 0, 255),
                3,
                tipLength=0.3
            )
            
            # Trigger label
            cv2.putText(
                frame,
                "TOP EDGE TRIGGER",
                (arrow_x - 90, y_start - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )
        
        elif self.check_mode == "bottom_edge":
            # Draw RED trigger line at zone end
            cv2.line(
                frame,
                (x_start, y_end),
                (x_end, y_end),
                (0, 0, 255),  # Red
                thickness + 2
            )
        
        # Add zone label
        label = f"ZONE ({self.check_mode.upper()})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        font_thickness = 2
        
        # Get text size
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        
        # Draw text background
        text_x = x_start + 15
        text_y = y_start + 35
        cv2.rectangle(
            frame,
            (text_x - 8, text_y - text_h - 8),
            (text_x + text_w + 8, text_y + 8),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            label,
            (text_x, text_y),
            font,
            font_scale,
            (0, 0, 0),  # Black text
            font_thickness
        )
        
        return frame
    
    def get_zone_info(self) -> dict:
        """Get zone configuration as dict"""
        return {
            "x_start": self.x_start,
            "x_end": self.x_end,
            "y_start": self.y_start,
            "y_end": self.y_end,
            "check_mode": self.check_mode,
        }


# Global instance
_zone = None

def get_detection_zone() -> DetectionZone:
    """Get global detection zone instance"""
    global _zone
    if _zone is None:
        from app_config import (DETECTION_ZONE_CHECK_MODE,
                                DETECTION_ZONE_X_END, DETECTION_ZONE_X_START,
                                DETECTION_ZONE_Y_END, DETECTION_ZONE_Y_START)
        _zone = DetectionZone(
            x_start=DETECTION_ZONE_X_START,
            x_end=DETECTION_ZONE_X_END,
            y_start=DETECTION_ZONE_Y_START,
            y_end=DETECTION_ZONE_Y_END,
            check_mode=DETECTION_ZONE_CHECK_MODE
        )
    return _zone


def reset_detection_zone():
    """Reset zone (for testing)"""
    global _zone
    _zone = None