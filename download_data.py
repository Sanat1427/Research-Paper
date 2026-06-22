"""
Kaggle dataset download helper.

Usage:
    python download_data.py --kaggle-json path/to/kaggle.json
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from config import DATA_ROOT


NASA_DATASET = "vinayak123tyagi/bearing-dataset"
PHM_DATASET = "alanhabrony/ieee-phm-2012-data-challenge"


def download_dataset(slug: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        slug,
        "-p",
        str(dest),
        "--unzip",
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NASA IMS and PHM 2012 datasets")
    parser.add_argument("--nasa-only", action="store_true")
    parser.add_argument("--phm-only", action="store_true")
    args = parser.parse_args()

    download_both = not args.nasa_only and not args.phm_only

    if download_both or args.nasa_only:
        download_dataset(NASA_DATASET, DATA_ROOT / "nasa_ims")
    if download_both or args.phm_only:
        download_dataset(PHM_DATASET, DATA_ROOT / "phm2012")

    print("Done. Data root:", DATA_ROOT)


if __name__ == "__main__":
    main()
