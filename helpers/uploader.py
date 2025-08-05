import datetime
import os
import shutil
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def upload_today_errors():
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    destination_folder = os.getenv("DESTINATION_UPLOAD")

    # Loop folder yang mau diupload dan hapus
    for folder_type in ["results", "errors"]:
        source_folder = os.path.join("captures", folder_type, today)
        if not os.path.exists(source_folder):
            print(f"[UPLOAD] No source folder upload for today: {source_folder}")
            continue

        for file in os.listdir(source_folder):
            source_path = os.path.join(source_folder, file)
            destination_path = os.path.join(destination_folder, file)
            if os.path.isfile(source_path):
                shutil.copy2(source_path, destination_path)
                print(f"[UPLOAD] Uploading {source_path}...")

        print(f"[UPLOAD] Done uploading files from {source_folder} to {destination_folder}")
        shutil.rmtree(source_folder)
        print(f"[UPLOAD] Deleted folder {source_folder}")
