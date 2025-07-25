from ultralytics import YOLO
import cv2
import datetime
import os
from helpers.scheduler import start_scheduler


files = {"video": ["production.mp4", "top-angle-landscape.mp4", "top-angle-potrait.mp4"], "image": []}

model_version = "v3"
sub_version = "5" # "v?.?"
test_type = "webcam"  #"video" # "image", "video" or "webcam"
file_index = None

if(file_index is None and test_type != "webcam"):
    file_name= ""
    source = f"dataset/test/{test_type}/"
if(test_type== "webcam"):
    file_name= ""
    source = 0
else :
    file_name= files[test_type][file_index]
    source = f"dataset/test/{test_type}/{file_name}"

model = YOLO(f"models/ripe/ripe_{model_version}.{sub_version}.pt")

cap = cv2.VideoCapture(0)  # webcam

# APScheduler 
start_scheduler()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Copy raw frame for capture purpose
    raw_frame = frame.copy()

    # ROI Box in center
    h, w, _ = frame.shape
    roi_size = 350
    x1 = w//2 - roi_size//2
    y1 = h//2 - roi_size//2
    x2 = x1 + roi_size
    y2 = y1 + roi_size

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # ROI Box

    # YOLO Prediction 
    results = model.predict(raw_frame, conf=0.8, verbose=False)[0]
    annotated_frame = results.plot()

    cv2.imshow("YOLO with ROI", annotated_frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('c'):  # Capture button
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        timestamp_metadata = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

        # Create capture per day directory if it doesn't exist
        date_folder = datetime.datetime.now().strftime("%Y-%m-%d")
        capture_directory = f"errors/{date_folder}"
        os.makedirs(capture_directory, exist_ok=True)

        # Save image and metadata
        img_filename = f"errors/{date_folder}/{timestamp}.jpg"
        txt_filename = f"errors/{date_folder}/{timestamp}.txt"

        # Save with bounding box
        cv2.imwrite(img_filename, annotated_frame)

        # Get the prediction results from the last model run
        prediction = "unknown"
        confidence = 0.0
        if len(results.boxes) > 0:
            top_box = results.boxes[0]
            prediction = model.names[int(top_box.cls[0])]
            confidence = float(top_box.conf[0])

        # Write metadata to text file
        with open(txt_filename, "w") as f:
            f.write(f"timestamp: {timestamp_metadata}\n")
            f.write(f"image_path: {img_filename}\n")
            f.write(f"ai_prediction: {prediction}\n")
            f.write(f"ai_confidence: {confidence:.2f}\n")

        print(f"✅ Captured at {timestamp}, saved to {img_filename}")
        print(f"📄 Metadata saved to {txt_filename}")


cap.release()
cv2.destroyAllWindows()

model.predict(
    source=source,
    conf=0.8,
    show=True if test_type == "images" else True,
    save=True,
    save_txt=False,
    save_conf=False,
    name=f"{model_version}.{sub_version}",
    project=f"test_result/{test_type}/{file_name}",
    exist_ok=True,
    line_width=3,
    device="cpu",
    # stream=True ## stream using camera
)
