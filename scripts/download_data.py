"""Download the IBM Telco Customer Churn dataset and verify its checksum.

Usage: python scripts/download_data.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import config  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="download again even if present")
    args = parser.parse_args()

    target = config.DATA_RAW
    if target.exists() and not args.force:
        if sha256(target) == config.DATASET_SHA256:
            print(f"Dataset already present and verified: {target}")
            return 0
        print("Existing file has an unexpected checksum, downloading again.")

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {config.DATASET_URL}")
    try:
        with urllib.request.urlopen(config.DATASET_URL, timeout=60) as resp:
            content = resp.read()
    except OSError as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1

    digest = hashlib.sha256(content).hexdigest()
    if digest != config.DATASET_SHA256:
        print(f"Checksum mismatch (got {digest}). File NOT saved.", file=sys.stderr)
        return 1
    target.write_bytes(content)
    print(f"Saved and verified: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
