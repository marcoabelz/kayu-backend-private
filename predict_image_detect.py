import datetime
import glob
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

# ===================== CONFIG =====================
logging.getLogger("ultralytics").setLevel(logging.WARNING)

# Path ke folder gambar
IMAGE_FOLDER = "/home/abel-linux/Desktop/Works/Delta-Anugrah/Sawit/sawit/image"  # Ganti sesuai path kamu
OUTPUT_FOLDER = "test_results"

# Model paths
MODEL_SIZE = "n"
MODEL_VERSION = "det_v1"
CLS_MODEL_SIZE = "m"
CLS_MODEL_VERSION = "cls_v1"
DETECTION_MODEL_PATH = f"models/release_model/ripe_{MODEL_SIZE}_{MODEL_VERSION}.pt"
CLASSIFY_MODEL_PATH = f"models/release_model/ripe_{CLS_MODEL_SIZE}_{CLS_MODEL_VERSION}.pt"

# Detection settings
CONF_THRESHOLD = 0.75
VOTE_THRESHOLD = 3

# Drawing settings
BORDER_THICKNESS = 2
FONT_SCALE = 0.7
FONT_THICKNESS = 2

# Mode settings
SHOW_IMAGES = True      # Tampilkan window opencv
SAVE_RESULTS = True     # Simpan hasil ke file
RANDOM_ORDER = False    # Random atau sequential
DELAY_SECONDS = 2       # Delay antar gambar

# ===================== INIT =====================
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Check models
if not os.path.exists(DETECTION_MODEL_PATH):
    raise FileNotFoundError(f"Model deteksi tidak ditemukan: {DETECTION_MODEL_PATH}")
if not os.path.exists(CLASSIFY_MODEL_PATH):
    raise FileNotFoundError(f"Model klasifikasi tidak ditemukan: {CLASSIFY_MODEL_PATH}")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Load models
detect_model = YOLO(DETECTION_MODEL_PATH)
classify_model = YOLO(CLASSIFY_MODEL_PATH)
if device == 'cuda':
    detect_model.to(device).half()
    classify_model.to(device).half()

# ===================== FUNCTIONS =====================
def load_images(folder_path):
    """Load semua gambar dari folder"""
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))
        image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))
    
    print(f"Found {len(image_files)} images in {folder_path}")
    return image_files

def classify_crop(crop):
    """Klasifikasi crop dari detection"""
    if crop.size == 0 or crop.ndim != 3 or crop.shape[2] not in [1, 3]:
        return None, 0.0 
    try:
        cls_result = classify_model.predict(crop, verbose=False)[0]
        if cls_result.probs is None:
            print("Warning: No probability data from prediction")
            return None, 0.0
        cls_name = cls_result.names[int(cls_result.probs.top1)]
        score = float(cls_result.probs.top1conf)  
        return cls_name, score
    except Exception as e:
        print(f"Error in classification: {e}")
        return None, 0.0

def draw_boxes(frame, results, classifications=None):
    """Draw bounding boxes dan labels"""
    for i, box in enumerate(results.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        
        # Get classification result
        if classifications and i < len(classifications):
            label, cls_score = classifications[i]
            if label:
                color = (0, 0, 255) if "rej" in label.lower() else (0, 255, 0)
                text = f"{label} ({cls_score:.2f})"
            else:
                color = (128, 128, 128)
                text = f"Det ({conf:.2f})"
        else:
            color = (128, 128, 128)
            text = f"Det ({conf:.2f})"
        
        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BORDER_THICKNESS)
        
        # Draw label background
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
        cv2.rectangle(frame, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
        
        # Draw text
        cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                   FONT_SCALE, (255, 255, 255), FONT_THICKNESS)
    
    return frame

def process_image(image_path):
    """Process single image"""
    print(f"\nProcessing: {os.path.basename(image_path)}")
    
    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Failed to load image: {image_path}")
        return None
    
    # Detection
    results = detect_model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    
    if len(results.boxes) == 0:
        print("No objects detected")
        if SHOW_IMAGES:
            cv2.imshow("Result", frame)
            cv2.waitKey(DELAY_SECONDS * 1000)
        return None
    
    print(f"Detected {len(results.boxes)} objects")
    
    # Classification for each detection
    classifications = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        crop = frame[y1:y2, x1:x2]
        cls_name, score = classify_crop(crop)
        classifications.append((cls_name, score))
        
        if cls_name:
            status = "FAIL" if "rej" in cls_name.lower() else "PASS"
            print(f"  - {cls_name}: {score:.2f} ({status})")
    
    # Draw results
    annotated_frame = draw_boxes(frame.copy(), results, classifications)
    
    # Save results
    if SAVE_RESULTS:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = Path(image_path).stem
        output_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_{timestamp}_result.jpg")
        cv2.imwrite(output_path, annotated_frame)
        
        # Save metadata
        meta_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_{timestamp}_meta.json")
        meta_data = {
            "original_image": image_path,
            "timestamp": datetime.datetime.now().isoformat(),
            "detections": len(results.boxes),
            "classifications": [
                {
                    "bbox": box.xyxy[0].tolist(),
                    "confidence": float(box.conf[0]),
                    "classification": cls_name,
                    "cls_confidence": score,
                    "status": "FAIL" if cls_name and "rej" in cls_name.lower() else "PASS"
                }
                for box, (cls_name, score) in zip(results.boxes, classifications)
            ]
        }
        
        with open(meta_path, 'w') as f:
            json.dump(meta_data, f, indent=2)
        
        print(f"Results saved to: {output_path}")
    
    # Show image
    if SHOW_IMAGES:
        # Resize if too big
        h, w = annotated_frame.shape[:2]
        if w > 1200:
            scale = 1200 / w
            new_w, new_h = int(w * scale), int(h * scale)
            annotated_frame = cv2.resize(annotated_frame, (new_w, new_h))
        
        cv2.imshow("Result", annotated_frame)
        key = cv2.waitKey(DELAY_SECONDS * 1000)
        
        # Controls
        if key & 0xFF == ord('q'):
            return "quit"
        elif key & 0xFF == ord('s'):
            # Skip to next
            return "skip"
        elif key & 0xFF == ord('p'):
            # Pause
            print("Paused - press any key to continue")
            cv2.waitKey(0)
    
    return "continue"

def main():
    """Main function"""
    print(f"Image Testing Mode")
    print(f"Image folder: {IMAGE_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print(f"Detection model: {DETECTION_MODEL_PATH}")
    print(f"Classification model: {CLASSIFY_MODEL_PATH}")
    print(f"Device: {device}")
    print(f"Show images: {SHOW_IMAGES}")
    print(f"Save results: {SAVE_RESULTS}")
    print(f"Random order: {RANDOM_ORDER}")
    print(f"Delay: {DELAY_SECONDS}s")
    print("\nControls:")
    print("  q - quit")
    print("  s - skip current image") 
    print("  p - pause")
    print("=" * 50)
    
    # Load images
    if not os.path.exists(IMAGE_FOLDER):
        print(f"Image folder not found: {IMAGE_FOLDER}")
        return
    
    image_files = load_images(IMAGE_FOLDER)
    if not image_files:
        print("No images found!")
        return
    
    # Shuffle if random mode
    if RANDOM_ORDER:
        random.shuffle(image_files)
        print("Processing in random order")
    
    # Process images
    try:
        for i, image_path in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}]", end=" ")
            result = process_image(image_path)
            
            if result == "quit":
                break
            elif result == "skip":
                continue
                
        print("\nProcessing complete!")
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        if SHOW_IMAGES:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    # Command line arguments
    if len(sys.argv) > 1:
        IMAGE_FOLDER = sys.argv[1]
    
    # Run modes
    if "--no-show" in sys.argv:
        SHOW_IMAGES = False
    if "--no-save" in sys.argv:
        SAVE_RESULTS = False
    if "--random" in sys.argv:
        RANDOM_ORDER = True
    if "--fast" in sys.argv:
        DELAY_SECONDS = 0.5
    
    main()