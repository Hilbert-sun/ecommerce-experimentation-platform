#!/usr/bin/env python3
"""Download only the configured REES46 monthly CSV from Kaggle."""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

from ecommerce_experiment.config import load_config, project_path


def main() -> None:
    config = load_config()
    handle = config["data"]["kaggle_handle"]
    source_file = config["data"]["source_file"]
    raw_dir = project_path("data", "raw")
    destination = raw_dir / source_file
    raw_dir.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        print(f"Source already exists: {destination} ({destination.stat().st_size / 1e9:.2f} GB)")
        return

    downloaded = Path(kagglehub.dataset_download(handle, path=source_file, output_dir=str(raw_dir)))
    if downloaded.is_dir():
        candidates = list(downloaded.rglob(source_file))
        if not candidates:
            raise FileNotFoundError(f"Kaggle download completed but {source_file} was not found")
        downloaded = candidates[0]
    if downloaded.resolve() != destination.resolve():
        shutil.move(str(downloaded), str(destination))
    print(f"Downloaded: {destination} ({destination.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
