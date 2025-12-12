import os
import queue
import threading

import torch
from dotenv import load_dotenv
from ultralytics import YOLO  # type: ignore

# Load environment variables
load_dotenv()

# =====================================================
# SOURCE CONFIGURATION (IMAGE / VIDEO / CAMERA)
# =====================================================
SOURCE_TYPE = os.getenv("SOURCE_TYPE", "camera").lower()

# Source paths
IMAGE_SOURCE_PATH = os.getenv("IMAGE_SOURCE_PATH", "test_images/gambar2.jpg")
VIDEO_SOURCE_PATH = os.getenv("VIDEO_SOURCE_PATH", "test_videos/wood_test.mp4")
VIDEO_LOOP = os.getenv("VIDEO_LOOP", "true").lower() == "true"

# Backward compatibility
USE_IMAGE_SOURCE = os.getenv("USE_IMAGE_SOURCE", "false").lower() == "true"
if USE_IMAGE_SOURCE:
    SOURCE_TYPE = "image"

print(f"📷 SOURCE TYPE: {SOURCE_TYPE.upper()}")

# =====================================================
# MODEL & CLASSES CONFIG
# =====================================================
WOOD_MODEL_PATH = str(os.getenv("WOOD_MODEL_PATH", "best_kayu_model.pt"))

CLASS_NAMES = ["dead eye", "live eye", "marrow", "pin hole"]

# Defect categories (case-insensitive matching)
HORIZONTAL_DEFECT = ["dead eye", "live eye", "pin hole"]
VERTICAL_DEFECT = ["marrow"]

# =====================================================
# DETECTION CONFIG
# =====================================================
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.5"))
DEFECT_MINIMUM_SIZE = int(os.getenv("DEFECT_MINIMUM_SIZE", "100"))
SAVE_MODE = os.getenv("SAVE_MODE", "all").lower()

# =====================================================
# DUPLICATE DETECTION CONFIG
# =====================================================
# Position-based duplicate detection
POSITION_TOLERANCE = int(os.getenv("POSITION_TOLERANCE", "50"))  # pixels
DUPLICATE_COOLDOWN = float(os.getenv("DUPLICATE_COOLDOWN", "3.0"))  # seconds

# Image source specific: prevent saving same image multiple times
IMAGE_SOURCE_SAVE_ONCE = os.getenv("IMAGE_SOURCE_SAVE_ONCE", "true").lower() == "true"

# =====================================================
# VISUALIZATION CONFIG
# =====================================================
BORDER_THICKNESS = int(os.getenv("BORDER_THICKNESS", "3"))
FONT_SCALE = float(os.getenv("FONT_SCALE", "10.0"))
FONT_THICKNESS = int(os.getenv("FONT_THICKNESS", "10"))

# =====================================================
# CAMERA CONFIG
# =====================================================
CAMERA_WIDTH = int(os.getenv("CAMERA_WIDTH", "1920"))
CAMERA_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "1080"))
CAMERA_FPS = int(os.getenv("CAMERA_FPS", "30"))

# =====================================================
# API CONFIG
# =====================================================
RUNNING_PORT = int(os.getenv("RUNNING_PORT", "8000"))
FRONTEND_URL = os.getenv("FRONTEND_URL", "*")
IMAGE_FOLDER = os.getenv("IMAGE_FOLDER", "captures")

# =====================================================
# WEBHOOK CONFIG
# =====================================================
ENABLE_WEBHOOK = os.getenv("ENABLE_WEBHOOK", "true").lower() == "true"
WEBHOOK_PREVIEW_MODE = os.getenv("WEBHOOK_PREVIEW_MODE", "true").lower() == "true"
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:2500")
BACKEND_API_VER = os.getenv("BACKEND_API_VER", "/api/v1")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "supersecret123")

# =====================================================
# UPLOAD SCHEDULER CONFIG
# =====================================================
DESTINATION_UPLOAD = os.getenv("DESTINATION_UPLOAD", "/home/admin-pc/Pictures")
UPLOAD_HOUR = int(os.getenv("UPLOAD_HOUR", "0"))
UPLOAD_MINUTE = int(os.getenv("UPLOAD_MINUTE", "0"))

# Tracking config (for camera source) 
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.8"))

# =====================================================
# DETECTION ZONE CONFIG
# =====================================================
# Detection zone untuk prevent partial object capture
# Format: (x_start_percent, x_end_percent, y_start_percent, y_end_percent)
# Example: (0.2, 0.8, 0.1, 0.9) = zone dari 20%-80% horizontal, 10%-90% vertical
DETECTION_ZONE_ENABLED = os.getenv("DETECTION_ZONE_ENABLED", "true").lower() == "true"

# Horizontal zone (0.0 - 1.0)
DETECTION_ZONE_X_START = float(os.getenv("DETECTION_ZONE_X_START", "0.3"))  # 30% dari kiri
DETECTION_ZONE_X_END = float(os.getenv("DETECTION_ZONE_X_END", "0.7"))      # 70% dari kiri

# Options: "top_edge", "bottom_edge", "center", "full"
DETECTION_ZONE_CHECK_MODE = os.getenv("DETECTION_ZONE_CHECK_MODE", "top_edge")

# Vertical zone (0.0 - 1.0) 
DETECTION_ZONE_Y_START = float(os.getenv("DETECTION_ZONE_Y_START", "0.0"))  # 0% dari atas (full height)
DETECTION_ZONE_Y_END = float(os.getenv("DETECTION_ZONE_Y_END", "1.0"))  
DETECTION_ZONE_START_Y = int(os.getenv("DETECTION_ZONE_START_Y", "1350"))
DETECTION_ZONE_END_Y = int(os.getenv("DETECTION_ZONE_END_Y", "400"))    # 100% dari atas

# Visualization
SHOW_DETECTION_ZONE = os.getenv("SHOW_DETECTION_ZONE", "true").lower() == "true"

print(f"🎯 Detection Zone: {'ENABLED' if DETECTION_ZONE_ENABLED else 'DISABLED'}")
if DETECTION_ZONE_ENABLED:
    print(f"   X: {DETECTION_ZONE_X_START*100:.0f}% - {DETECTION_ZONE_X_END*100:.0f}%")
    print(f"   Y: {DETECTION_ZONE_Y_START*100:.0f}% - {DETECTION_ZONE_Y_END*100:.0f}%")

# =====================================================
# DEFECT COLORS (BGR format for OpenCV)
# =====================================================
DEFECT_COLORS = {
    "dead eye": (0, 0, 255),
    "live eye": (0, 255, 255),
    "marrow": (0, 255, 0),
    "pin hole": (255, 0, 255),
}

# =====================================================
# DEFECT SEVERITY LEVELS
# =====================================================
DEFECT_SEVERITY = {
    "dead eye": "HIGH",
    "live eye": "MEDIUM",
    "marrow": "MEDIUM",
    "pin hole": "LOW",
}

# Check CUDA availability
USE_CUDA = torch.cuda.is_available()

if USE_CUDA:
    print(f"✅ CUDA Available! Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA Version: {torch.version.cuda}") # type: ignore
    device = "cuda:0"
else:
    print("⚠️ CUDA not available, using CPU")
    device = "cpu"

# Load YOLO model
if not os.path.exists(WOOD_MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found: {WOOD_MODEL_PATH}")

model = YOLO(WOOD_MODEL_PATH)

# Move to GPU
if device == 'cuda':
    model.to(device)
    print("🚀 Model running on GPU with FP32")
else:
    model.to(device)

print(f"🔥 Loading YOLO model from: {WOOD_MODEL_PATH}")
print(f"✅ Model loaded successfully on {device}")
print(f"📦 Model classes: {model.names}")
print(f"🎯 Detect mode: {SAVE_MODE.upper()}")

# Verify class names match
if len(model.names) != len(CLASS_NAMES):
    print(f"⚠️ WARNING: Class count mismatch!")
    print(f"   Config: {CLASS_NAMES}")
    print(f"   Model: {list(model.names.values())}")

# =====================================================
# 🔥 OPTIMIZED THREADING & QUEUE CONFIG
# =====================================================
camera = None
lock = threading.Lock()

# 🔥 Larger queues for smooth pipeline
frame_queue = queue.Queue(maxsize=30)      # ↑ 10 → 30 (more buffer)
detect_queue = queue.Queue(maxsize=20)     # ↑ New queue for detection results
result_queue = queue.Queue(maxsize=15)     # ↑ 5 → 15 (smooth streaming)
event_queue = queue.Queue()

# WebSocket clients
clients = []

# Main event loop (untuk async tasks)
main_loop = None

# Current truck ID
current_truck_id = None

# 🔥 Performance metrics
ENABLE_PERF_LOGGING = os.getenv("ENABLE_PERF_LOGGING", "false").lower() == "true"