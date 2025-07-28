import sys
import os
from ultralytics import YOLO

params = {
    "model_size": "m",
    "model_version": "v1",
    "test_type": "webcam",
    "conf": 0.8,
    "show": True,
    "device": "cpu",
    "source": None,
}

for arg in sys.argv[1:]:
    if ":=" in arg:
        key, value = arg.split(":=", 1)
        key = key.strip()
        value = value.strip()

        if key in ["conf"]:
            value = float(value)
        elif key in ["show"]:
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

files = {"image": []}
file_index = None

if custom_source is not None:
    source = custom_source
    if os.path.isdir(source):
        file_name = ""
        print(f"[INFO] Memproses semua gambar di folder: {source}")
    else:
        file_name = os.path.basename(source)
        print(f"[INFO] Memproses file tunggal: {file_name}")
elif test_type == "webcam":
    source = 0
    file_name = ""
    print("[INFO] Menggunakan webcam sebagai input.")
else:
    if file_index is None or len(files["image"]) == 0:
        raise ValuTeError("file_index harus diatur dan files['image'] tidak boleh kosong jika test_type == 'image'")
    file_name = files["image"][file_index]
    source = f"dataset/test/image/{file_name}"

model_path = f"models/release_model/ripe_{model_size}_{model_version}.pt"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model tidak ditemukan di path: {model_path}")

model = YOLO(model_path)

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
