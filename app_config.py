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
# SOURCE_TYPE options: "image", "video", "camera"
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

# IMPORTANT: Class names harus sesuai dengan training model YOLO
# Sesuaikan dengan hasil model.names dari model lu
CLASS_NAMES = ["dead eye", "live eye", "marrow", "pin hole"]

# Defect categories (case-insensitive matching)
HORIZONTAL_DEFECT = ["dead eye", "live eye", "pin hole"]
VERTICAL_DEFECT = ["marrow"]

# =====================================================
# DETECTION CONFIG
# =====================================================
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.5"))
DEFECT_MINIMUM_SIZE = int(os.getenv("DEFECT_MINIMUM_SIZE", "100"))  # pixels
SAVE_MODE = os.getenv("SAVE_MODE", "all").lower()  # Options: all, defect_only

# =====================================================
# VISUALIZATION CONFIG
# =====================================================
BORDER_THICKNESS = int(os.getenv("BORDER_THICKNESS", "3"))
FONT_SCALE = float(os.getenv("FONT_SCALE", "1"))
FONT_THICKNESS = int(os.getenv("FONT_THICKNESS", "2"))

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

# Tracking config
TRACK_PERSISTENCE_TIME = float(os.getenv("TRACK_PERSISTENCE_TIME", "5.0"))  
MOVEMENT_THRESHOLD = int(os.getenv("MOVEMENT_THRESHOLD", "50")) 
SAVE_COOLDOWN = float(os.getenv("SAVE_COOLDOWN", "3.0"))  
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.8"))

# =====================================================
# DEFECT COLORS (BGR format for OpenCV)
# =====================================================
DEFECT_COLORS = {
    "dead eye": (0, 0, 255),        # Bright Red (super kontras di kayu)
    "live eye": (0, 255, 255),      # Neon Yellow (paling keliatan)
    "marrow": (0, 255, 0),          # Neon Green (muda, sangat kontras)
    "pin hole": (255, 0, 255),      # Magenta / Pink Neon (kontras banget)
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

# Move to GPU and use half precision for speed
if device == 'cuda':
    model.to(device)
    # model.half()  # FP16 untuk inference lebih cepat
    print("🚀 Model running on GPU with FP32")
else:
    model.to(device)

print(f"🔥 Loading YOLO model from: {WOOD_MODEL_PATH}")
print(f"✅ Model loaded successfully on {device}")
print(f"📦 Model classes: {model.names}")
print(f" Detect mode: {SAVE_MODE.upper()}")

# Verify class names match
if len(model.names) != len(CLASS_NAMES):
    print(f"⚠️ WARNING: Class count mismatch!")
    print(f"   Config: {CLASS_NAMES}")
    print(f"   Model: {list(model.names.values())}")

# =====================================================
# CAMERA & THREADING CONFIG
# =====================================================
camera = None
lock = threading.Lock()

# Queues for frame processing
frame_queue = queue.Queue(maxsize=10)
result_queue = queue.Queue(maxsize=5)
event_queue = queue.Queue()

# WebSocket clients
clients = []

# Main event loop (untuk async tasks)
main_loop = None

# Current truck ID
current_truck_id = None
