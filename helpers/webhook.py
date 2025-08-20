import asyncio
import logging
import os

import httpx

BACKEND_URL = str(os.getenv("BACKEND_URL", "http://localhost:2500"))
BACKEND_API_VER = str(os.getenv("BACKEND_API_VER", "/api/v1"))

async def send_webhook(data: dict):
    url = f"{BACKEND_URL}{BACKEND_API_VER}/webhooks/qualitycontrols"
    print(f"Sending webhook to {url} with data: {data}")
    try:
        headers = {
            "Content-Type": "application/json",
            "x-webhook-secret": os.getenv("WEBHOOK_SECRET","supersecret123")
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.post(url, json=data, headers=headers)
            res.raise_for_status()
            print(f"Webhook sent ({res.status_code})")
    except Exception as e:
        logging.debug("Webhook server unavailable, skipped sending.")
        print(f"Error sending webhook: {e}")
        pass