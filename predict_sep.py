import sys
import os
import cv2
from ultralytics import YOLO

params = {
    "model_size": "n",
    "model_version": "det_v1",
    "cls_model_size": "m",
    "cls_model_version": "cls_v1",
    "test_type": "image",
    "conf": 0.75,
    "show": True,
    "device": "cpu",
    "source": None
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
cls_model_size = params["cls_model_size"]
cls_model_version = params["cls_model_version"]
conf = params["conf"]
show = params["show"]
device = params["device"]
custom_source = params["source"]

det_model_path = f"models/release_model/ripe_{model_size}_{model_version}.pt"
cls_model_path = f"models/release_model/ripe_{cls_model_size}_{cls_model_version}.pt"

if not os.path.exists(det_model_path):
    raise FileNotFoundError(f"Model deteksi tidak ditemukan: {det_model_path}")
if not os.path.exists(cls_model_path):
    raise FileNotFoundError(f"Model klasifikasi tidak ditemukan: {cls_model_path}")
if custom_source is None or not os.path.exists(custom_source):
    raise FileNotFoundError(f"Source tidak ditemukan: {custom_source}")

detect_model = YOLO(det_model_path)
classify_model = YOLO(cls_model_path)

output_dir = f"results/{model_size}_{model_version}"
os.makedirs(output_dir, exist_ok=True)

image_paths = [custom_source] if os.path.isfile(custom_source) else [
    os.path.join(custom_source, f) for f in os.listdir(custom_source)
    if f.lower().endswith((".jpg", ".png", ".jpeg"))
]

for img_path in image_paths:
    img = cv2.imread(img_path)
    if img is None:
        continue
    results = detect_model.predict(img, conf=conf, verbose=False)[0]
    if results.boxes and len(results.boxes) > 0:
        scores = results.boxes.conf
        best_idx = scores.argmax().item()
        box = results.boxes[best_idx]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        cls_result = classify_model.predict(crop, verbose=False)[0]
        cls_name = cls_result.names[int(cls_result.probs.top1)]
        score = float(cls_result.probs.top1conf)
        label = f"{cls_name} ({score:.2f})"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    name = os.path.basename(img_path)
    out_path = os.path.join(output_dir, f"out_{name}")
    cv2.imwrite(out_path, img)
    if show:
        cv2.imshow("Result", img)
        cv2.waitKey(1)

cv2.destroyAllWindows()
