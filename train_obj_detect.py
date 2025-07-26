import sys
import os
from ultralytics import YOLO

params = {
    "model_path": "",
    "data_yaml": "",
    "output_dir": "",
    "imgsz": 640,
    "epochs": 50,
    "batch": 32,
    "device": "0",
    "workers": 2,
    "patience": 20,
    "save_period": 10,
    "run_name": "yolo11n_run1",
    "seed": 42
}

for arg in sys.argv[1:]:
    if ":=" in arg:
        key, value = arg.split(":=", 1)
        key = key.strip()
        value = value.strip()
        if key in ["imgsz", "epochs", "batch", "workers", "patience", "save_period", "seed"]:
            value = int(value)
        if key in params:
            params[key] = value
        else:
            print(f"[Peringatan] Parameter '{key}' tidak dikenali. Diabaikan.")

model_path = params["model_path"]
data_yaml = params["data_yaml"]
output_dir = params["output_dir"]

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
if not os.path.exists(data_yaml):
    raise FileNotFoundError(f"YAML data tidak ditemukan: {data_yaml}")

model = YOLO(model_path)

model.train(
    data=data_yaml,
    imgsz=params["imgsz"],
    epochs=params["epochs"],
    batch=params["batch"],
    device=params["device"],
    workers=params["workers"],
    save=True,
    save_period=params["save_period"],
    patience=params["patience"],
    project=output_dir,
    name=params["run_name"],
    exist_ok=True,
    verbose=True,
    seed=params["seed"],
    plots=True
)

print(f"[INFO] Training selesai. Hasil disimpan di: {output_dir}/{params['run_name']}")

