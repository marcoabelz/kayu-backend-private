from apscheduler.schedulers.background import BackgroundScheduler
from helpers.uploader import upload_today_errors
import atexit

def start_scheduler():
    scheduler = BackgroundScheduler()

    # Jalankan setiap hari jam 00:00
    scheduler.add_job(upload_today_errors, 'cron', hour=0, minute=0)

    scheduler.start()

    # Pastikan scheduler dimatikan saat program exit
    atexit.register(lambda: scheduler.shutdown())
