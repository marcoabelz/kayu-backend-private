# Wood Defect Detection System (RT-DETR)

Sistem deteksi cacat kayu menggunakan RT-DETR dengan HikRobot camera, FastAPI backend, dan fitur lengkap (webhook, websocket, truck tracking).

## 🚀 Features

- ✅ RT-DETR model untuk deteksi cacat kayu real-time
- ✅ Support GPU (CUDA) dan CPU
- ✅ Deteksi 4 jenis cacat: Dead Eye, Life Eye, Marrow, Pin Hole
- ✅ Black cutting otomatis untuk horizontal/vertical defects
- ✅ FastAPI REST API dengan video streaming
- ✅ WebSocket untuk real-time updates ke frontend
- ✅ Webhook integration ke backend sistem
- ✅ Truck ID tracking untuk setiap deteksi
- ✅ Manual capture & Auto capture modes
- ✅ Statistics & daily reports
- ✅ Scheduled upload to network storage

---

## 📋 Prerequisites

### 1. Hardware Requirements

- **Camera**: HikRobot MV-CE050-31GC atau compatible
- **GPU**: NVIDIA GPU dengan CUDA support (recommended) atau CPU

### 2. Software Requirements

- **Conda**: Anaconda atau Miniconda
- **CUDA Toolkit**: 12.4 (jika pakai GPU)
- **HikRobot SDK**: MVS SDK untuk Python

---

## 🔧 Installation

### Step 1: Create Conda Environment

```bash
conda create -n kayu-env python=3.10 -y
conda activate kayu-env
```

### Step 2: Install PyTorch with CUDA Support

**Untuk GPU (CUDA 12.4):**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**Untuk CPU only:**

```bash
pip install torch torchvision torchaudio
```

**Verify CUDA:**

```python
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
```

### Step 3: Install Other Dependencies

```bash
pip install opencv-python
pip install ultralytics
pip install fastapi uvicorn
pip install httpx
pip install python-dotenv
pip install apscheduler
pip install pydantic
pip install websockets
```

**Atau install semua sekaligus:**

```bash
pip install -r requirements.txt
```

### Step 4: Install HikRobot Camera SDK

1. Download MVS SDK dari website HikRobot
2. Install SDK sesuai OS
3. Copy folder `MvImport` ke project directory

**Struktur folder:**

```
project/
├── MvImport/
│   ├── MvCameraControl_class.py
│   └── ...
├── services/
│   └── hikrobot_camera.py
├── helpers/
│   ├── webhook.py
│   └── uploader.py
├── predict_wood.py
├── app_config.py
└── ...
```

### Step 5: Setup Configuration

Copy `.env.example` ke `.env` dan sesuaikan:

```bash
cp .env.example .env
nano .env
```

**Contoh .env:**

```env
MODEL_PATH=best.pt
CONF_THRESHOLD=0.50
DEFECT_MINIMUM_SIZE=100

RUNNING_PORT=9000
FRONTEND_URL=http://localhost:3000

ENABLE_WEBHOOK=true
BACKEND_URL=http://192.168.1.100:2500
BACKEND_API_VER=/api/v1
WEBHOOK_SECRET=supersecret123

DESTINATION_UPLOAD=/mnt/shared/captures
UPLOAD_HOUR=0
UPLOAD_MINUTE=0
```

---

## 🎯 Usage

### Mode 1: Standalone Mode (OpenCV Window)

Untuk testing tanpa API:

```bash
conda activate kayu-env
python predict_wood.py
```

**Controls:**

- Press `q` to quit
- Press `s` to save current detection manually

Output akan tampil 2 frame side-by-side:

- **Left**: Annotated frame (dengan bounding boxes)
- **Right**: Cut frame (dengan black cuts)

---

### Mode 2: API Mode (Production)

Untuk production dengan FastAPI server:

```bash
conda activate kayu-env
python predict_wood.py --api
```

Server akan jalan di: `http://0.0.0.0:9000`

---

## 📡 API Endpoints

### 1. Video Stream

```
GET /api/video_feed
```

Returns MJPEG video stream dengan bounding boxes

### 2. Get Today's Results

```
GET /api/results_today
```

Returns semua deteksi hari ini dalam JSON array

### 3. Get Today's Statistics

```
GET /api/stats_today
```

Returns statistik harian:

```json
{
  "total_inspections": 150,
  "total_defects": 87,
  "defect_counts": {
    "Dead Eye": 25,
    "Life Eye": 30,
    "Marrow": 20,
    "Pin Hole": 12
  },
  "severity_counts": {
    "HIGH": 55,
    "MEDIUM": 20,
    "LOW": 12
  }
}
```

### 4. Set Truck ID

```
POST /api/set_truck
Content-Type: application/json

{
  "truck_id": "TRUCK-001"
}
```

### 5. Manual Capture

```
POST /api/manual_capture
```

Trigger manual capture & detection

### 6. WebSocket (Real-time Updates)

```
WS /ws/results
```

Real-time notifications untuk setiap deteksi baru

---

## 🔍 Detection Logic

### Class Mapping

Model RT-DETR menggunakan 4 class:

```python
CLASS_NAMES = ["Dead Eye", "Life Eye", "Marrow", "Pin Hole"]
```

**PENTING**: Pastikan `cls_id` dari model sesuai dengan index CLASS_NAMES!

### Black Cutting Strategy

**Horizontal Defects** (Dead Eye, Life Eye, Pin Hole):

- Cut FULL WIDTH dari kiri ke kanan
- Expand khusus untuk "Life Eye": 25% up, 60% down

**Vertical Defects** (Marrow):

- Cut FULL HEIGHT dari atas ke bawah

### Severity Levels

```python
DEFECT_SEVERITY = {
    "Dead Eye": "HIGH",
    "Life Eye": "HIGH",
    "Marrow": "MEDIUM",
    "Pin Hole": "LOW",
}
```

### Auto Save Logic

- Deteksi akan auto-save setiap **1 detik**
- Hanya defect dengan area >= `DEFECT_MINIMUM_SIZE` yang disave
- Primary defect = defect dengan confidence tertinggi
- Generate 2 images: `annotated` dan `cut`

---

## 📁 File Structure

```
captures/
├── results/
│   └── 2024-12-08/
│       ├── 2024-12-08_120530_123456_auto.jpg       # Annotated
│       ├── 2024-12-08_120530_123456_auto_cut.jpg   # Cut
│       └── 2024-12-08_120530_123456_auto_wood_defect.json
└── errors/
    └── 2024-12-08/
        └── ...
```

**JSON Format:**

```json
{
  "timestamp": "2024-12-08T12:05:30.123456",
  "image_path": "captures/results/2024-12-08/..._auto.jpg",
  "image_cut_path": "captures/results/2024-12-08/..._auto_cut.jpg",
  "primary_defect": "Dead Eye",
  "confidence": 0.95,
  "severity": "HIGH",
  "total_defects": 3,
  "all_defects": [...],
  "status": "FAIL",
  "capture_type": "auto",
  "truck_id": "TRUCK-001"
}
```

---

## 🐛 Troubleshooting

### 1. Invalid Class ID Error

```
⚠️ WARNING: Invalid class ID 75, skipping...
```

**Solusi:**

- Check apakah `best.pt` model cocok dengan `CLASS_NAMES`
- Pastikan model di-train dengan 4 class yang sama
- Kalau model beda, update `CLASS_NAMES` di `app_config.py`

### 2. CUDA Out of Memory

```
RuntimeError: CUDA out of memory
```

**Solusi:**

- Reduce batch size atau image resolution
- Atau pakai CPU mode dengan set `device = "cpu"` di `app_config.py`

### 3. Camera Not Found

```
[ERROR] No camera found, return code: -1
```

**Solusi:**

- Check koneksi kamera (USB/GigE)
- Test dengan MVS client dari HikRobot
- Pastikan SDK terinstall dengan benar

### 4. Webhook Failed

```
Error sending webhook: Connection refused
```

**Solusi:**

- Check `BACKEND_URL` di `.env`
- Pastikan backend server jalan
- Test dengan: `curl -X POST http://backend-url/api/v1/webhooks/qualitycontrols`

---

## 🚀 Performance Tips

### GPU Optimization

1. **Enable CUDA**: Pastikan PyTorch detect GPU dengan `torch.cuda.is_available()`
2. **Batch Processing**: Untuk multiple images, gunakan batch inference
3. **Mixed Precision**: Gunakan FP16 untuk inference lebih cepat
4. **Stream Processing**: Queue size optimal = 5-10 frames

### Camera Settings

- **Exposure**: Auto atau manual sesuai lighting
- **Gain**: Minimal untuk reduce noise
- **Frame Rate**: 15-30 FPS optimal untuk wood detection
- **Resolution**: 1920x1080 atau sesuai kebutuhan

---

## 📞 Support

Untuk pertanyaan atau issues:

1. Check dokumentasi RT-DETR: https://docs.ultralytics.com/models/rtdetr/
2. Check HikRobot SDK documentation
3. Contact: [your-email@example.com]

---

## 📝 License

[Your License Here]

---

## 🎉 Credits

- **RT-DETR**: Ultralytics
- **HikRobot SDK**: Hikvision
- **FastAPI**: https://fastapi.tiangolo.com/

---

**Last Updated**: 2024-12-08
