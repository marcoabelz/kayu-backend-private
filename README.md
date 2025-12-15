# Wood Defect Detection System

Sistem deteksi cacat kayu real-time menggunakan YOLO/RT-DETR dengan HikRobot camera dan FastAPI backend.

## 🚀 Quick Start

### Prerequisites

- **Hardware**: HikRobot camera (MV-CE050-31GC atau compatible)
- **Software**: Anaconda/Miniconda, NVIDIA GPU dengan CUDA support (optional)

### Installation

```bash
# 1. Create conda environment
conda create -n kayu-env python=3.10 -y
conda activate kayu-env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Check NVIDIA driver (untuk GPU)
nvidia-smi

# 4. Install PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Verify CUDA
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
```

### Configuration

Copy `.env.example` ke `.env` dan sesuaikan:

```env
# Server
RUNNING_PORT=8000

# Backend Integration
BACKEND_URL=http://localhost:2500
BACKEND_API_VER=/api/v1
ENABLE_WEBHOOK=true
WEBHOOK_SECRET=supersecret123

# Source (pilih salah satu)
SOURCE_TYPE=camera  # Options: image, video, camera

# Model
WOOD_MODEL_PATH=models/best_kayu_model.pt
CONF_THRESHOLD=0.5

# Camera Settings
CAMERA_WIDTH=1920
CAMERA_HEIGHT=1080
CAMERA_FPS=30

# Duplicate Prevention
POSITION_TOLERANCE=50      # pixels
DUPLICATE_COOLDOWN=3.0     # seconds

# Detection Zone (prevent partial objects)
DETECTION_ZONE_ENABLED=true
DETECTION_ZONE_START_Y=1350  # Bottom boundary
DETECTION_ZONE_END_Y=400     # Top boundary
```

---

## 🎯 Usage

### Mode 1: API Mode (Production)

```bash
conda activate kayu-env
python predict.py --api
```

Server runs at: `http://0.0.0.0:8000`

### Mode 2: Window Mode (Testing)

```bash
conda activate kayu-env
python predict.py
```

**Controls:**

- Press `q` to quit
- Press `s` to save current detection manually

---

## 📡 API Endpoints

| Endpoint              | Method | Description                 |
| --------------------- | ------ | --------------------------- |
| `/api/video_feed`     | GET    | MJPEG video stream          |
| `/api/results_today`  | GET    | Semua deteksi hari ini      |
| `/api/stats_today`    | GET    | Statistik harian            |
| `/api/set_truck`      | POST   | Set truck ID                |
| `/api/manual_capture` | POST   | Trigger manual capture      |
| `/ws/results`         | WS     | Real-time detection updates |

**Example Stats Response:**

```json
{
  "total_inspections": 150,
  "total_defects": 87,
  "defect_counts": {
    "Dead Eye": 25,
    "Life Eye": 30,
    "Marrow": 20,
    "Pin Hole": 12
  }
}
```

---

## 🔍 Input Sources

### 1. Image Source

```env
SOURCE_TYPE=image
IMAGE_SOURCE_PATH=test_images/gambar2.jpg
```

### 2. Video Source

```env
SOURCE_TYPE=video
VIDEO_SOURCE_PATH=test_videos/wood.mp4
VIDEO_LOOP=false
```

### 3. Camera Source (HikRobot)

```env
SOURCE_TYPE=camera
VIDEO_LOOP=true
```

---

## 📁 Output Structure

```
captures/
├── results/
│   └── 2024-12-15/
│       ├── 2024-12-15_120530_auto.jpg          # Annotated
│       ├── 2024-12-15_120530_auto_cut.jpg      # Cut
│       └── 2024-12-15_120530_auto.json         # Metadata
└── errors/
```

**JSON Format:**

```json
{
  "timestamp": "2024-12-15T12:05:30.123456",
  "primary_defect": "Dead Eye",
  "confidence": 0.95,
  "severity": "HIGH",
  "total_defects": 3,
  "truck_id": "TRUCK-001",
  "status": "FAIL"
}
```

---

## 🎛️ Key Features

- ✅ **Multi-source input**: Image, video, atau live camera
- ✅ **Duplicate prevention**: Position tolerance + cooldown timer
- ✅ **Detection zone**: Hindari partial object capture
- ✅ **Real-time webhook**: Auto kirim ke backend system
- ✅ **WebSocket updates**: Real-time notification ke frontend
- ✅ **Auto cutting**: Black cutting horizontal/vertical defects
- ✅ **Scheduled upload**: Auto upload ke network storage

---

## 🐛 Troubleshooting

### CUDA Out of Memory

```bash
# Pakai CPU mode
# Set di app_config.py: device = "cpu"
```

### Camera Not Found

```bash
# Check koneksi camera
# Test dengan MVS client dari HikRobot
```

### Webhook Failed

```bash
# Check BACKEND_URL di .env
curl -X POST http://localhost:2500/api/v1/webhooks/qualitycontrols
```

---

## 📞 Support

- **YOLO Docs**: https://docs.ultralytics.com/
- **RT-DETR Docs**: https://docs.ultralytics.com/models/rtdetr/
- **HikRobot SDK**: Official MVS documentation

---

**Last Updated**: 2024-12-15
