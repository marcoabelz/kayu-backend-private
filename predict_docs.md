# Prediction Script Documentation

This document provides an overview of the prediction script located in `predict.py`.

## Key Components

### 1. Input Files

- **Supported Types**: `image`, `video`, `webcam`
- **File List**: Defined in the `files` dictionary.
  - Example for videos: `production.mp4`, `top-angle-landscape.mp4`, `top-angle-potrait.mp4`

### 2. Model Version

- **Version**: `v3`
- **Sub-version**: `5`
- The script uses the trained model located at `models/ripe/ripe_v3.5.pt`.

### 3. Prediction Configuration

The prediction process is configured with the following parameters:

- **Source**: Input source for prediction (image, video, or webcam).
- **Confidence Threshold**: `0.8`
- **Display Output**: Enabled for videos and webcam, disabled for images.
- **Save Output**: Enabled.
- **Save Text**: Disabled.
- **Save Confidence**: Disabled.
- **Line Width**: `3`
- **Device**: `cpu`

### 4. Output

The prediction results are saved in the `test_result` directory under the corresponding type (e.g., `images`, `video`).

## Code Walkthrough

### Input File Configuration

```python
files = {"video": ["production.mp4", "top-angle-landscape.mp4", "top-angle-potrait.mp4"], "image": []}
```

The `files` dictionary contains the list of available input files for videos and images.

### Source Selection

```python
if(file_index is None and test_type != "webcam"):
    file_name= ""
    source = f"dataset/test/{test_type}/"
if(test_type== "webcam"):
    file_name= ""
    source = -1
else :
    file_name= files[test_type][file_index]
    source = f"dataset/test/{test_type}/{file_name}"
```

The script determines the input source based on the `test_type` and `file_index` variables.

- **Webcam**: `source = -1`
- **Video/Image**: Path to the file or directory.

### Loading the Trained Model

```python
model = YOLO(f"models/ripe/ripe_{model_version}.{sub_version}.pt")
```

The trained model is loaded from the specified path.

### Performing Predictions

```python
model.predict(
    source=source,
    conf=0.8,
    show=False if test_type == "images" else True,
    save=True,
    save_txt=False,
    save_conf=False,
    name=f"{model_version}.{sub_version}",
    project=f"test_result/{test_type}/{file_name}",
    exist_ok=True,
    line_width=3,
    device="cpu",
)
```

The `predict` method is called with the following parameters:

- **source**: Input source for prediction.
- **conf**: Confidence threshold for predictions.
- **show**: Whether to display the output.
- **save**: Whether to save the output.
- **save_txt**: Whether to save predictions as text.
- **save_conf**: Whether to save confidence scores.
- **name**: Name of the output directory.
- **project**: Path to save the output.
- **exist_ok**: Allows overwriting existing files.
- **line_width**: Line width for bounding boxes.
- **device**: Device to use for predictions (CPU in this case).

## Notes

- Ensure the input files are correctly placed in the `dataset/test` directory.
- The `test_result` directory must exist or be created by the script.
- Predictions on CPU may be slower compared to GPU.
