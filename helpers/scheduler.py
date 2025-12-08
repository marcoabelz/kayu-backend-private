import atexit
import os

from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv

from helpers.uploader import upload_today_errors

# Load environment variables from .env file
load_dotenv()


def start_scheduler():
    scheduler = BackgroundScheduler()

    upload_hour = int(os.getenv("UPLOAD_HOUR", "0"))
    upload_minute = int(os.getenv("UPLOAD_MINUTE", "0"))

    scheduler.add_job(upload_today_errors, 'cron', hour=upload_hour, minute=upload_minute)
    scheduler.start()
    atexit.register(lambda: scheduler.shutdown())

