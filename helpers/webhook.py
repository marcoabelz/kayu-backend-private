import logging
import os
import json
import httpx
import datetime

BACKEND_URL = str(os.getenv("BACKEND_URL", "http://localhost:2500"))
BACKEND_API_VER = str(os.getenv("BACKEND_API_VER", "/api/v1"))

async def send_webhook(data: dict):
    url = f"{BACKEND_URL}{BACKEND_API_VER}/webhooks/wood-quality-controls"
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

def preview_webhook(payload):
    """
    Preview webhook payload in console and save to file
    Useful for frontend integration testing
    """
    print("\n" + "="*80)
    print("📡 WEBHOOK PAYLOAD PREVIEW")
    print("="*80)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("="*80 + "\n")
    
    # Save to file for easy reference
    preview_dir = "webhook_previews"
    os.makedirs(preview_dir, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    preview_file = os.path.join(preview_dir, f"webhook_{timestamp}.json")
    
    with open(preview_file, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Webhook preview saved to: {preview_file}\n")
