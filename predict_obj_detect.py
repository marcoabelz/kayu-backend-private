import sys
import os
from ultralytics import YOLO

# --- Default values ---
params = {
    "model_size": "m",
    "model_version": "v1",
    "test_type": "image",  # "webcam", "image", or "video"
    "conf": 0.8,
    "show": True,
    "device": "cpu",
    "source": None,
}

# --- Manual parser: handle input like `key:=value` ---
for arg in sys.argv[1:]:
    if ":=" in arg:
        key, value = arg.split(":=", 1)
        key = key.strip()
        value = value.strip()
        if key == "conf":
            value = float(value)
        elif key == "show":
            value = value.lower() == "true"
        if key in params:
            params[key] = value
        else:
            print(f"[Peringatan] Parameter '{key}' tidak dikenali. Diabaikan.")

model_size = params["model_size"]
model_version = params["model_version"]
test_type = params["test_type"]
conf = params["conf"]
show = params["show"]
device = params["device"]
custom_source = params["source"]

# --- Penentuan sumber (source) ---
if custom_source is not None:
    source = custom_source
    if os.path.isdir(source):
        file_name = ""  # folder, tidak satu file
        print(f"[INFO] Memproses semua gambar di folder: {source}")
    else:
        file_name = os.path.basename(source)
        print(f"[INFO] Memproses file tunggal: {file_name}")
elif test_type == "webcam":
    source = 0
    file_name = ""
    print("[INFO] Menggunakan webcam sebagai input.")
else:
    raise ValueError("Source input harus diberikan jika bukan webcam.")

# --- Load model ---
model_path = f"models/release_model/ripe_{model_size}_{model_version}.pt"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model tidak ditemukan di path: {model_path}")

model = YOLO(model_path)

# --- Predict ---
model.predict(
    source=source,
    conf=conf,
    show=show,
    save=True,
    save_txt=False,
    save_conf=False,
    name=f"{model_size}.{model_version}",
    project=f"test_result/{test_type}/{file_name}",
    exist_ok=True,
    line_width=3,
    device=device,
)

