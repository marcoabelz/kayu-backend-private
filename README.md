# How to Run

## Install all dependencies

```bash
pip install -r requirements.txt
```

## Running the Script

To run the `predict.py` script, follow these steps:

1. **Ensure Dependencies Are Installed**
   Make sure all required dependencies are installed. You can install them using:

   ```bash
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

5. **View Results**
   - The results will be saved in the `test_result/` directory under the corresponding type (`images` or `video`).
   - For webcam predictions, the output will be displayed in real-time.
