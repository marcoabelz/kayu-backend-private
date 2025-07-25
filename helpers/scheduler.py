from apscheduler.schedulers.background import BackgroundScheduler
from helpers.uploader import upload_today_errors
import atexit
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

def start_scheduler():
    scheduler = BackgroundScheduler()

    # Jalankan setiap hari jam 00:00
    scheduler.add_job(upload_today_errors, 'cron', hour=os.getenv("UPLOAD_HOUR"), minute=os.getenv("MINUTE_HOUR"))

    scheduler.start()

    # Pastikan scheduler dimatikan saat program exit
    atexit.register(lambda: scheduler.shutdown())
