"""
Download the MovieLens `ml-latest-small` dataset (~1 MB, 100k ratings) into
the data/ directory. After this runs, the rest of the project automatically
uses the real data instead of the synthetic fallback.

    python scripts/download_data.py
"""

import io
import os
import sys
import zipfile
import urllib.request

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    target = os.path.join(DATA_DIR, "ml-latest-small", "ratings.csv")
    if os.path.isfile(target):
        print(f"[download] Already present at {target}")
        return
    print(f"[download] Fetching {URL} ...")
    try:
        with urllib.request.urlopen(URL, timeout=60) as resp:
            blob = resp.read()
    except Exception as e:
        print(f"[download] FAILED: {e}")
        print("[download] No internet? That's fine — the project will use the")
        print("[download] synthetic dataset automatically. You can also download")
        print("[download] the zip manually from grouplens.org and unzip it into data/.")
        sys.exit(1)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(DATA_DIR)
    print(f"[download] Done. Extracted to {os.path.join(DATA_DIR, 'ml-latest-small')}")


if __name__ == "__main__":
    main()
