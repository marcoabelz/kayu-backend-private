import cv2


def draw_fps_on_frame(frame, fps):
    """Draw FPS counter on frame"""
    # Draw background rectangle
    cv2.rectangle(frame, (10, 10), (200, 60), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (200, 60), (0, 255, 0), 2)
    
    # Draw FPS text
    fps_text = f"FPS: {fps:.2f}"
    cv2.putText(
        frame,
        fps_text,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        2
    )
    
    return frame