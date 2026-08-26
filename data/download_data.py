"""
Dataset download script.
Downloads the Credit Card Fraud Detection dataset without needing a Kaggle account.
Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

import os
import sys
import requests
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATASET_PATH, DATASET_URL


def download_dataset():
    """Download the credit card fraud dataset."""
    if DATASET_PATH.exists():
        size_mb = DATASET_PATH.stat().st_size / (1024 * 1024)
        print(f"✅ Dataset already exists at {DATASET_PATH} ({size_mb:.1f} MB)")
        return True

    print(f"📥 Downloading dataset from {DATASET_URL}...")
    print("   This may take 1-2 minutes depending on your internet speed.")

    try:
        response = requests.get(DATASET_URL, stream=True, timeout=120)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

        with open(DATASET_PATH, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        pct = (downloaded / total_size) * 100
                        print(f"\r   Progress: {pct:.1f}% ({downloaded // (1024*1024)} MB)", end="")

        print(f"\n✅ Dataset downloaded successfully to {DATASET_PATH}")
        size_mb = DATASET_PATH.stat().st_size / (1024 * 1024)
        print(f"   Size: {size_mb:.1f} MB")
        return True

    except requests.exceptions.RequestException as e:
        print(f"\n❌ Download failed: {e}")
        print("\n🔄 Try these backup options:")
        print("   1. Download manually from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print(f"   2. Place the file at: {DATASET_PATH}")
        return False


if __name__ == "__main__":
    success = download_dataset()
    if not success:
        sys.exit(1)
