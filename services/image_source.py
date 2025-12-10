import time

import cv2

from app_config import IMAGE_SOURCE_PATH, frame_queue


# =====================================================
# IMAGE SOURCE MODE (for testing with images)
# =====================================================
def capture_frames_from_image():
    """Capture frames from image file (loops the same image)"""
    print(f"📷 IMAGE SOURCE MODE: Loading from {IMAGE_SOURCE_PATH}")
    
    img = cv2.imread(IMAGE_SOURCE_PATH)
    if img is None:
        print(f"❌ Error: Cannot load image from {IMAGE_SOURCE_PATH}")
        return
    
    print(f"✅ Image loaded: {img.shape}")
    
    while True:
        # Put the same image to queue (simulating camera)
        if not frame_queue.full():
            frame_queue.put(img.copy())
        time.sleep(0.033)  # ~30 FPS simulation