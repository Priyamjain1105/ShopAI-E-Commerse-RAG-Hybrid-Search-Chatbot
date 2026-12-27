import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the same directory as this script
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

access_key = (os.getenv("UNSPLASH_ACCESS_KEY") or "").strip()
query = "running shoes"

print(f".env path: {env_path} (exists={env_path.exists()})")
print(f"Key loaded: {bool(access_key)} (length={len(access_key)})")

if not access_key:
    raise SystemExit("ERROR: UNSPLASH_ACCESS_KEY is empty or missing.")

url = f"https://api.unsplash.com/search/photos?query={urllib.parse.quote(query)}&per_page=1"
req = urllib.request.Request(
    url,
    headers={
        "Authorization": f"Client-ID {access_key}",
        "User-Agent": "ShopAI-RAG-Test/1.0",
    },
)

try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        results = body.get("results") or []
        print(f"SUCCESS: HTTP {resp.status}, results={len(results)}")
        if results:
            print("Sample image URL:", results[0]["urls"]["small"])
except urllib.error.HTTPError as e:
    print(f"HTTP ERROR: {e.code} {e.reason}")
    print("Response body:", e.read().decode("utf-8", errors="replace"))
except Exception as e:
    print(f"REQUEST ERROR: {e}")
