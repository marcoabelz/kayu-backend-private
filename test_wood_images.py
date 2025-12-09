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

# Import dari app_config
from app_config import (BORDER_THICKNESS, CONF_THRESHOLD, DEFECT_COLORS,
                        DEFECT_SEVERITY, FONT_SCALE, FONT_THICKNESS,
                        IMAGE_FOLDER, WOOD_MODEL_PATH, device, model)

# ===================== CONFIG =====================
logging.getLogger("ultralytics").setLevel(logging.WARNING)

# Output folder
OUTPUT_FOLDER = "test_results"

# Detection settings
IOU_THRESHOLD = 0.45

# Mode settings
SHOW_IMAGES = True      # Tampilkan window opencv
SAVE_RESULTS = True     # Simpan hasil ke file
RANDOM_ORDER = False    # Random atau sequential
DELAY_SECONDS = 2       # Delay antar gambar (detik)

# ===================== INIT =====================
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print(f"✅ Wood defect model loaded from app_config")
print(f"📋 Classes: {model.names}")

# ===================== FUNCTIONS =====================
def load_images(folder_path):
    """Load semua gambar dari folder"""
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))
        image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))
    
    print(f"📁 Found {len(image_files)} images in {folder_path}")
    return image_files


def get_defect_color(label):
    """Get color for defect type"""
    return DEFECT_COLORS.get(label.lower(), (0, 255, 0))


def get_defect_severity(label):
    """Get severity level for defect type"""
    return DEFECT_SEVERITY.get(label.lower(), "UNKNOWN")


def draw_boxes(frame, results):
    """Draw bounding boxes untuk detected defects"""
    if results.boxes is None or len(results.boxes) == 0:
        return frame
    
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        print(f"CLS_ID: {cls_id}")
        
        # Validate cls_id (skip jika invalid)
        if cls_id not in results.names:
            continue
        
        label = results.names[cls_id]
        score = float(box.conf[0])
        
        # Get color based on defect type
        color = get_defect_color(label)
        severity = get_defect_severity(label)
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BORDER_THICKNESS)
        
        # Prepare text with severity
        text = f"{label} ({score:.2f}) [{severity}]"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
        
        # Draw text background
        cv2.rectangle(frame, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
        
        # Draw text
        cv2.putText(
            frame, text, (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE, (255, 255, 255),
            FONT_THICKNESS
        )
    
    return frame


def process_image(image_path):
    """Process single image"""
    print(f"\n{'='*60}")
    print(f"📸 Processing: {os.path.basename(image_path)}")
    
    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Failed to load image: {image_path}")
        return None
    
    h, w = frame.shape[:2]
    print(f"📐 Image size: {w}x{h}")
    
    # Run detection
    results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)[0]
    
    # FILTER: Buang semua detection dengan class ID >= 4 (pretrained residue)
    if results.boxes is not None and len(results.boxes) > 0:
        valid_boxes = []
        invalid_count = 0
        
        for box in results.boxes:
            cls_id = int(box.cls[0])
            print(f"CLS_ID: {cls_id}")
            # HANYA TERIMA class 0-3 (Dead Eye, Live Eye, Marrow, Pin Hole)
            if cls_id < 4:
                valid_boxes.append(box)
            else:
                invalid_count += 1
        
        if invalid_count > 0:
            print(f"⚠️  Filtered out {invalid_count} invalid detection(s) (class ID >= 4)")
        
        # Update results dengan hanya boxes yang valid
        if len(valid_boxes) == 0:
            results.boxes = None
        else:
            # Rebuild boxes object dengan hanya valid detections
            import torch
            from ultralytics.engine.results import Boxes
            
            valid_data = torch.stack([b.data[0] for b in valid_boxes])
            results.boxes = Boxes(valid_data, results.orig_shape)
    
    if results.boxes is None or len(results.boxes) == 0:
        print("❌ No valid defects detected")
        if SHOW_IMAGES:
            cv2.imshow("Wood Defect Detection - Test", frame)
            cv2.waitKey(DELAY_SECONDS * 1000)
        return None
    
    print(f"✅ Detected {len(results.boxes)} valid defect(s)")
    
    # Collect all defects (sudah di-filter di atas, semua pasti valid class 0-3)
    defects_found = []
    for i, box in enumerate(results.boxes, 1):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        label = results.names[cls_id]
        score = float(box.conf[0])
        severity = get_defect_severity(label)
        
        defect_width = x2 - x1
        defect_height = y2 - y1
        defect_area = defect_width * defect_height
        
        defects_found.append({
            "id": i,
            "class": label,
            "confidence": round(score, 3),
            "severity": severity,
            "bbox": {
                "x_min": x1,
                "y_min": y1,
                "x_max": x2,
                "y_max": y2
            },
            "area": defect_area
        })
        
        print(f"  [{i}] {label}: {score:.3f} (Severity: {severity}) - Area: {defect_area}px²")
    
    # Draw results
    annotated_frame = draw_boxes(frame.copy(), results)
    
    # Check if ada valid defects setelah filter
    if len(defects_found) == 0:
        print("❌ No valid defects found (all detections have invalid class IDs)")
        print("⚠️  Possible issues:")
        print("   - Wrong model loaded (might be COCO/pretrained model)")
        print("   - Model classes don't match expected classes")
        print(f"   - Expected classes: {list(model.names.values())}")
        
        if SHOW_IMAGES:
            cv2.imshow("Wood Defect Detection - Test", annotated_frame)
            cv2.waitKey(DELAY_SECONDS * 1000)
        return None
    
    # Get primary defect (highest confidence)
    primary_defect = max(defects_found, key=lambda x: x['confidence'])
    
    # Add summary text on image
    summary_y = 30
    cv2.putText(annotated_frame, f"Total Defects: {len(defects_found)}", 
                (10, summary_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Save results
    if SAVE_RESULTS:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = Path(image_path).stem
        
        # Save annotated image
        output_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_{timestamp}_result.jpg")
        cv2.imwrite(output_path, annotated_frame)
        
        # Save metadata JSON
        meta_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_{timestamp}_meta.json")
        
        meta_data = {
            "original_image": image_path,
            "timestamp": datetime.datetime.now().isoformat(),
            "image_size": {"width": w, "height": h},
            "total_defects": len(defects_found),
            "primary_defect": primary_defect['class'],
            "primary_confidence": primary_defect['confidence'],
            "primary_severity": primary_defect['severity'],
            "all_defects": defects_found,
            "status": "FAIL" if primary_defect['severity'] in ["HIGH", "MEDIUM"] else "WARNING",
        }
        
        with open(meta_path, 'w') as f:
            json.dump(meta_data, f, indent=2)
        
        print(f"💾 Results saved:")
        print(f"   Image: {output_path}")
        print(f"   Meta:  {meta_path}")
    
    # Show image
    if SHOW_IMAGES:
        # Resize jika terlalu besar
        display_frame = annotated_frame.copy()
        if w > 1200:
            scale = 1200 / w
            new_w, new_h = int(w * scale), int(h * scale)
            display_frame = cv2.resize(display_frame, (new_w, new_h))
        
        cv2.imshow("Wood Defect Detection - Test", display_frame)
        key = cv2.waitKey(DELAY_SECONDS * 1000)
        
        # Controls
        if key & 0xFF == ord('q'):
            return "quit"
        elif key & 0xFF == ord('s'):
            # Skip to next
            print("⏭️  Skipping to next image...")
            return "skip"
        elif key & 0xFF == ord('p'):
            # Pause
            print("⏸️  Paused - press any key to continue")
            cv2.waitKey(0)
        elif key & 0xFF == ord('r'):
            # Re-process with different threshold
            print("🔄 Re-processing...")
            return "reprocess"
    
    return "continue"


def main():
    """Main function"""
    print("="*60)
    print("🪵 WOOD DEFECT DETECTION - IMAGE TEST MODE 🪵")
    print("="*60)
    print(f"📂 Image folder: {IMAGE_FOLDER}")
    print(f"📂 Output folder: {OUTPUT_FOLDER}")
    print(f"🤖 Model: {WOOD_MODEL_PATH}")
    print(f"🖥️  Device: {device}")
    print(f"📊 Confidence threshold: {CONF_THRESHOLD}")
    print(f"👁️  Show images: {SHOW_IMAGES}")
    print(f"💾 Save results: {SAVE_RESULTS}")
    print(f"🔀 Random order: {RANDOM_ORDER}")
    print(f"⏱️  Delay: {DELAY_SECONDS}s")
    print(f"\n📋 Defect Classes:")
    for cls_id, cls_name in model.names.items():
        severity = get_defect_severity(cls_name)
        print(f"   [{cls_id}] {cls_name} - Severity: {severity}")
    print("\n⌨️  Controls:")
    print("   q - quit")
    print("   s - skip current image") 
    print("   p - pause")
    print("   r - reprocess with different settings")
    print("="*60)
    
    # Load images
    if not os.path.exists(IMAGE_FOLDER):
        print(f"\n⚠️  Image folder not found: {IMAGE_FOLDER}")
        print(f"📁 Please check the IMAGE_FOLDER path in app_config.py")
        return
    
    image_files = load_images(IMAGE_FOLDER)
    if not image_files:
        print(f"\n⚠️  No images found in {IMAGE_FOLDER}!")
        print(f"📝 Supported formats: jpg, jpeg, png, bmp, tiff")
        return
    
    # Shuffle if random mode
    if RANDOM_ORDER:
        random.shuffle(image_files)
        print("🔀 Processing in random order")
    
    # Process images
    try:
        processed = 0
        skipped = 0
        
        for i, image_path in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}]", end=" ")
            result = process_image(image_path)
            
            if result == "quit":
                print("\n👋 Quit by user")
                break
            elif result == "skip":
                skipped += 1
                continue
            elif result == "reprocess":
                # Reprocess same image (decrement counter)
                i -= 1
                continue
            
            processed += 1
        
        print("\n" + "="*60)
        print("✅ Processing complete!")
        print(f"📊 Summary:")
        print(f"   Total images: {len(image_files)}")
        print(f"   Processed: {processed}")
        print(f"   Skipped: {skipped}")
        if SAVE_RESULTS:
            print(f"   Results saved in: {OUTPUT_FOLDER}")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user (Ctrl+C)")
    
    finally:
        if SHOW_IMAGES:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    # Command line arguments - bisa override IMAGE_FOLDER
    custom_image_folder = None
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        custom_image_folder = sys.argv[1]
    
    # Run modes
    if "--no-show" in sys.argv:
        SHOW_IMAGES = False
    if "--no-save" in sys.argv:
        SAVE_RESULTS = False
    if "--random" in sys.argv:
        RANDOM_ORDER = True
    if "--fast" in sys.argv:
        DELAY_SECONDS = 0.5
    
    # Print usage if help requested
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Usage: python test_wood_images.py [IMAGE_FOLDER] [OPTIONS]")
        print("\nOptions:")
        print("  --no-show         Don't display images")
        print("  --no-save         Don't save results")
        print("  --random          Process in random order")
        print("  --fast            Use 0.5s delay")
        print("\nExamples:")
        print("  python test_wood_images.py")
        print("  python test_wood_images.py /path/to/images")
        print("  python test_wood_images.py --random --fast")
        print("\nNote: Default IMAGE_FOLDER from app_config.py:")
        print(f"  {IMAGE_FOLDER}")
        sys.exit(0)
    
    # Use custom folder if provided, otherwise use from app_config
    if custom_image_folder:
        IMAGE_FOLDER = custom_image_folder
        print(f"📂 Using custom image folder: {IMAGE_FOLDER}")
    else:
        print(f"📂 Using IMAGE_FOLDER from app_config.py: {IMAGE_FOLDER}")
    
    main()