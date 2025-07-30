import sys
import os
import cv2
import time
from ultralytics import YOLO

def is_image_file(filename):
    return filename.lower().endswith((".jpg", ".jpeg", ".png"))

def is_video_file(filename):
    return filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))

params = {
    "model_size": "n",
    "model_version": "det_v1",
    "cls_model_size": "m",
    "cls_model_version": "cls_v1",
    "test_type": "image",        # 'image' atau 'video'
    "conf": 0.75,
    "show": True,
    "device": "cpu",
    "source": None
}

# Parameter parser
for arg in sys.argv[1:]:
    if ":=" in arg:
        key, value = arg.split(":=", 1)
        key = key.strip()
        value = value.strip()
        if key in ["conf"]:
            value = float(value)
        elif key in ["show"]:
            value = value.lower() == "true"
        elif key == "source":
            try:
                value = int(value)
            except:
                pass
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
test_type = params["test_type"]

det_model_path = f"models/release_model/ripe_{model_size}_{model_version}.pt"
cls_model_path = f"models/release_model/ripe_{cls_model_size}_{cls_model_version}.pt"

if not os.path.exists(det_model_path):
    print(f"[Peringatan] Model deteksi tidak ditemukan: {det_model_path}")
    raise FileNotFoundError(f"Model deteksi tidak ditemukan: {det_model_path}")
if not os.path.exists(cls_model_path):
    print(f"[Peringatan] Model klasifikasi tidak ditemukan: {cls_model_path}")
    raise FileNotFoundError(f"Model klasifikasi tidak ditemukan: {cls_model_path}")

detect_model = YOLO(det_model_path)
classify_model = YOLO(cls_model_path)

output_dir = f"results/{model_size}_{model_version}"
os.makedirs(output_dir, exist_ok=True)

# ==== Fungsi visualisasi label dengan warna dan ukuran sesuai kelas ====
def draw_label(img, x1, y1, x2, y2, cls_name, score):
    # --- Warna dan teks berdasarkan kelas ---
    if cls_name.lower().startswith("acc"):
        box_color = (0, 255, 0)     # Hijau untuk Acc
    else:
        box_color = (0, 0, 255)     # Merah untuk Rej

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.1
    font_thickness = 3
    label = f"{cls_name} ({score:.2f})"

    # Gambar kotak deteksi
    cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 3)
    # Hitung ukuran teks
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
    # Gambar background label (agar tulisan jelas)
    cv2.rectangle(img, (x1, y1 - text_h - 10), (x1 + text_w, y1), box_color, -1)
    # Tulis label (tebal, besar, warna putih)
    cv2.putText(img, label, (x1, y1 - 5), font, font_scale, (255,255,255), font_thickness, cv2.LINE_AA)

# ========== Mode: IMAGE ==========
if test_type == "image":
    image_paths = []
    if isinstance(custom_source, int):
        print(f"[Peringatan] Mode 'image' tidak mendukung webcam/source integer!")
        raise ValueError("Gunakan 'video' mode untuk webcam atau video capture.")
    elif os.path.isfile(custom_source) and is_image_file(custom_source):
        image_paths = [custom_source]
    elif os.path.isdir(custom_source):
        image_paths = [
            os.path.join(custom_source, f)
            for f in os.listdir(custom_source)
            if is_image_file(f)
        ]
    else:
        print(f"[Peringatan] Source file/folder tidak ditemukan: {custom_source}")
        raise FileNotFoundError(f"Source tidak ditemukan: {custom_source}")

    if len(image_paths) == 0:
        print(f"[Peringatan] Tidak ada file gambar (.jpg/.jpeg/.png) ditemukan di: {custom_source}")
    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f"[Peringatan] Gambar gagal dibaca: {img_path}")
            continue
        results = detect_model.predict(img, conf=conf, verbose=False)[0]
        # Proses SEMUA bounding box
        if results.boxes and len(results.boxes) > 0:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    print(f"[Peringatan] Crop kosong pada: {img_path}")
                    continue
                cls_result = classify_model.predict(crop, verbose=False)[0]
                cls_name = cls_result.names[int(cls_result.probs.top1)]
                score = float(cls_result.probs.top1conf)
                draw_label(img, x1, y1, x2, y2, cls_name, score)
        name = os.path.basename(img_path)
        out_path = os.path.join(output_dir, f"out_{name}")
        cv2.imwrite(out_path, img)
        if show:
            cv2.imshow("Result", img)
            cv2.waitKey(1)
    cv2.destroyAllWindows()

# ========== Mode: VIDEO ==========
elif test_type == "video":
    cap = None
    if isinstance(custom_source, int):
        cap = cv2.VideoCapture(custom_source)
        name = "webcam"
    elif os.path.isfile(str(custom_source)) and is_video_file(str(custom_source)):
        cap = cv2.VideoCapture(custom_source)
        name = os.path.splitext(os.path.basename(str(custom_source)))[0]
    else:
        print(f"[Peringatan] File video tidak ditemukan: {custom_source}")
        raise FileNotFoundError(f"File video tidak ditemukan: {custom_source}")

    if not cap or not cap.isOpened():
        print(f"[Peringatan] File video atau webcam tidak dapat dibuka: {custom_source}")
        raise FileNotFoundError(f"File video/webcam tidak dapat dibuka: {custom_source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 1 else 25

    out_path = os.path.join(output_dir, f"out_{name}.mp4")
    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height)
    )
    if not writer.isOpened():
        print(f"[Peringatan] Gagal membuka writer video: {out_path}")
        raise RuntimeError(f"Gagal membuat file video output: {out_path}")
    print(f"[INFO] Menyimpan hasil ke: {out_path}")

    while cap.isOpened():
        ret, img = cap.read()
        if not ret:
            break
        start_time = time.time()
        results = detect_model.predict(img, conf=conf, verbose=False)[0]
        # Proses SEMUA bounding box
        if results.boxes and len(results.boxes) > 0:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                crop = img[y1:y2, x1:x2]
                if crop.size != 0:
                    cls_result = classify_model.predict(crop, verbose=False)[0]
                    cls_name = cls_result.names[int(cls_result.probs.top1)]
                    score = float(cls_result.probs.top1conf)
                    draw_label(img, x1, y1, x2, y2, cls_name, score)
        elapsed = time.time() - start_time
        curr_fps = 1.0 / (elapsed + 1e-6)
        fps_text = f"FPS: {curr_fps:.2f}"
        cv2.putText(img, fps_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        writer.write(img)
        if show:
            cv2.imshow("Result", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

else:
    print(f"[Peringatan] test_type harus 'image' atau 'video', sekarang: {test_type}")
    raise ValueError(f"test_type harus 'image' atau 'video', sekarang: {test_type}")

