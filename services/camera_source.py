import time

import cv2

from app_config import IMAGE_SOURCE_PATH, frame_queue, camera, lock
from services.hikrobot_camera import HikrobotCamera

def get_camera():
    """Initialize HikRobot camera"""
    global camera
    if camera is None:
        camera = HikrobotCamera()
        camera.connect()
    return camera

# =====================================================
# CAMERA SOURCE MODE (for production with HikRobot)
# =====================================================
def capture_frames_from_camera():
    """Capture frames from HikRobot camera"""
    print("📷 CAMERA SOURCE MODE: Connecting to HikRobot camera...")
    cam = get_camera()
    print("✅ Camera connected")
    
    while True:
        with lock:
            frame = cam.grab_frame()
        if frame is None:
            continue
        if not frame_queue.full():
            frame_queue.put(frame)
        time.sleep(0.001)