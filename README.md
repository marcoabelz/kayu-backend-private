# How to Run

## Install all Dependencies

```bash
pip install -r requirements.txt
```

## Running the Script

To run the `predict.py` script, follow these steps:

1. **Ensure Dependencies Are Installed**  
   Make sure all required dependencies are installed:

   ```bash
   python3 -m venv/venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Prepare Input Files**

   - Place the input files (images or videos) in the appropriate directories under `dataset/test/`.
   - For webcam predictions, ensure a webcam is connected to your system.

3. **Configure the Script**  
   Open `predict.py` and configure the following variables as needed:

   - `test_type`: Set to `"image"`, `"video"`, or `"webcam"` depending on the input type.
   - `file_index`: Specify the index of the file in the `files` dictionary for `image` or `video` types. Leave as `None` to process all files in the directory.

4. **Run the Script**  
   Execute the script using:

   ```bash
   python predict.py
   ```

   Or, to run in API mode:

   ```bash
   python predict.py --api
   ```

5. **View Results**
   - The results will be saved in the `test_result/` directory under the corresponding type (`images` or `video`).
   - For webcam predictions, the output will be displayed in real-time.
   - For API mode, access the video feed at `http://0.0.0.0:8000/api/video_feed` and results at `http://0.0.0.0:8000/api/results_today`.

##

To run the `predict_image_detect.py` script, follow these steps:

1. **Place the image in the image folder**
2. **Open predict_image_detect.py**

   - `IMAGE_FOLDER` directory for image source
   - `OUTPUT_FOLDER` folder for output

3. **Run the following command**

```
python predict_image_detect.py
```

4. **The results will be saved in the `OUTPUT_FOLDER`**

##

## Capture Mode & Auto-Send to Pipeline

While running the script in webcam mode, you can press the **`C` key** to capture the current frame. In API mode, use the `/api/capture_reject` endpoint to manually capture a frame.

When captured:

- The frame will be saved into the `/captures/results/YYYY-MM-DD/` folder.
- A text metadata file will also be saved with:
  - Timestamp
  - Image path
  - AI prediction result
  - Confidence score
  - Capture type (manual or auto)

This is useful for collecting edge cases or errors to improve your dataset and model over time.

- Captured image and metadata will also be **automatically sent** to the pipeline endpoint defined in your `.env` as `DESTINATION_UPLOAD`.

## API Endpoints

When running in API mode (`python predict.py --api`), the following endpoints are available:

- **GET `/api/video_feed`**: Streams real-time video with detection and classification results.
- **GET `/api/results_today`**: Retrieves all detection results for the current day.
- **POST `/api/capture_reject`**: Manually captures a frame and marks it as "reject".
- **WebSocket `/ws/results`**: Receives real-time updates for detection events.

## Training Object Detection Model

To train or retrain the object detection model, use:

```bash
python train_obj_detect.py model_path:=path_to_model.pt data_yaml:=path_to_data.yaml output_dir:=output_folder/
```

- Make sure `data_yaml` points to the correct YOLO-format dataset configuration.
- Results will be saved in the folder specified by `output_dir`.

## Training Object Classification Model

To train or retrain the object classification model, use:

```bash
python train_obj_clas.py model_path:=path_to_model.pt data_dir:=dataset_folder output_dir:=output_folder/
```

- `data_dir` should contain `train/` and `val/` subdirectories for training and validation data.
- The output and checkpoints will be saved to the folder specified in `output_dir`.

## Running Object Detection Prediction

To run object detection (for images or webcam):

```bash
python predict_obj_detect.py source:=path_to_image.jpg
```

- You can also use a folder as input, or omit `source` to use the webcam.

## Running Detection + Classification Pipeline

To run detection and then classification on each detected object:

```bash
python predict_sep.py source:=path_to_image_or_folder
```

- This will crop the detected object and classify it using the classification model.

## Common Parameters

All scripts can be configured using command line arguments in the format `parameter:=value`.

| Parameter           | Description                                                   | Example                  | Applies to       |
| ------------------- | ------------------------------------------------------------- | ------------------------ | ---------------- |
| `model_path`        | Path to the YOLO model to be used for training or prediction  | models/ripe_m.pt         | train, predict   |
| `data_yaml`         | Path to the YOLO-format dataset configuration (for detection) | dataset/data.yaml        | train_obj_detect |
| `data_dir`          | Path to dataset directory (must have train/ and val/ folders) | dataset_cls/             | train_obj_clas   |
| `output_dir`        | Output folder for training results and logs                   | output/                  | train            |
| `imgsz`             | Input image size (default 640)                                | 640                      | train            |
| `epochs`            | Number of training epochs                                     | 50                       | train            |
| `batch`             | Batch size for training                                       | 32                       | train            |
| `device`            | Device to use (cpu, 0, 1, etc)                                | 0                        | train, predict   |
| `workers`           | Number of data loader workers                                 | 2                        | train            |
| `patience`          | Early stopping patience (epochs)                              | 20                       | train            |
| `save_period`       | Save model every n epochs                                     | 10                       | train            |
| `run_name`          | Name for the training run/experiment                          | yolo11n_run1             | train            |
| `seed`              | Random seed for reproducibility                               | 42                       | train            |
| `conf`              | Confidence threshold for prediction                           | 0.75                     | predict          |
| `show`              | Show prediction results in a window (True/False)              | True                     | predict          |
| `source`            | Path to input image, folder, or set 0 for webcam              | test.jpg or folder/ or 0 | predict          |
| `model_size`        | Model size to use (e.g., n, m, l)                             | m                        | predict          |
| `model_version`     | Model version (e.g., v1, v2, etc)                             | v1                       | predict          |
| `cls_model_size`    | Size of the classification model                              | m                        | predict_sep      |
| `cls_model_version` | Version of the classification model                           | cls_v1                   | predict_sep      |
