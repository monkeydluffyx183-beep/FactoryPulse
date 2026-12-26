#!/usr/bin/env python3
"""Download public FactoryPulse datasets with safe, explicit behavior.

NASA C-MAPSS and IMS often require accepting portal terms.  This script never
bypasses that step: those datasets have manual instructions, while AI4I has a
best-effort direct download.  No dataset is bundled in Git.
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

AI4I_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
CMAPSS_URL = "https://data.nasa.gov/download/m4g5-jtyh/application%2Fzip"


def safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            target = (destination / member.filename).resolve()
            if destination != target and destination not in target.parents:
                raise ValueError(f"unsafe archive member: {member.filename}")
        zip_file.extractall(destination)


def download_ai4i(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "ai4i2020.zip"
    print(f"Downloading AI4I 2020 to {destination}")
    with urllib.request.urlopen(AI4I_URL, timeout=45) as response:
        archive.write_bytes(response.read())
    safe_extract(archive, destination)
    archive.unlink()
    return destination


def manual_instructions(raw_dir: Path) -> None:
    print(f"""
Manual dataset steps (portal terms apply):
  C-MAPSS: download Turbofan Engine Degradation Simulation Data Set from
    https://www.nasa.gov/intelligent-systems-division/ and place train_FD001.txt,
    test_FD001.txt, and RUL_FD001.txt in {raw_dir / "cmapss"}.
  IMS Bearings: download the IMS Bearing Dataset from the NASA prognostics
    repository and place the test-folder CSV files in {raw_dir / "ims_bearings"}.
  AI4I 2020: use --dataset ai4i or download the UCI ZIP manually into
    {raw_dir / "ai4i_2020"}.
""")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ai4i", "cmapss", "ims", "all"), default="all")
    parser.add_argument("--output", default="data/raw")
    args = parser.parse_args()
    raw_dir = Path(args.output)
    for name in ("cmapss", "ims_bearings", "ai4i_2020"):
        (raw_dir / name).mkdir(parents=True, exist_ok=True)
    if args.dataset in {"ai4i", "all"}:
        try:
            download_ai4i(raw_dir / "ai4i_2020")
        except Exception as exc:
            print(f"AI4I download failed: {exc}; use the manual instructions below.")
    if args.dataset in {"cmapss", "ims", "all"}:
        manual_instructions(raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
