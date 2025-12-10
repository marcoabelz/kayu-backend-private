import time
import cv2

from app_config import VIDEO_SOURCE_PATH, frame_queue, VIDEO_LOOP


# =====================================================
# VIDEO SOURCE MODE (for testing with video files)
# =====================================================
def capture_frames_from_video():
    """Capture frames from video file"""
    
    print(f"🎥 VIDEO SOURCE MODE: Loading from {VIDEO_SOURCE_PATH}")
    
    cap = cv2.VideoCapture(VIDEO_SOURCE_PATH)
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video file {VIDEO_SOURCE_PATH}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"✅ Video loaded:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Total frames: {total_frames}")
    print(f"   Duration: {duration:.2f}s")
    print(f"   Video will loop continuously...")
    
    frame_delay = 1.0 / fps if fps > 0 else 0.033
    
    while True:
        ret, frame = cap.read()
        
        # Loop video when finished
        if not ret:  # Video ended
            if VIDEO_LOOP:
                # Loop mode: restart
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                # Stop mode: finish
                print("✅ Video finished")
                frame_queue.put(None)  # Signal end
                break
        
        # Put frame to queue
        if not frame_queue.full():
            frame_queue.put(frame)
        
        time.sleep(frame_delay)