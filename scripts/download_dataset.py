#!/usr/bin/env python3
"""
Download dataset from Kaggle using kagglehub
Modify the dataset path as needed for traffic sign datasets

Author: Sevendi Eldrige Rifki Poluan
Year: 2026
"""

import kagglehub
import os
import shutil
from pathlib import Path

def download_dataset(dataset_name: str, output_dir: str = None):
    """
    Download dataset from Kaggle
    
    Args:
        dataset_name: Kaggle dataset identifier (e.g., 'pkdarabi/cardetection')
        output_dir: Output directory path
    """
    # Default to data/ directory relative to the project root (one level up from scripts/)
    if output_dir is None:
        script_dir = Path(__file__).parent
        output_dir = str(script_dir.parent / "data")
    print(f"Downloading dataset: {dataset_name}")
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Download dataset
    path = kagglehub.dataset_download(dataset_name)
    print(f"Downloaded to: {path}")
    
    source_dir = Path(path)
    if not source_dir.exists():
        raise FileNotFoundError(f"Downloaded path does not exist: {source_dir}")

    source_items = list(source_dir.iterdir())
    if len(source_items) == 0:
        print("Cache path is empty, retrying with force_download=True...")
        path = kagglehub.dataset_download(dataset_name, force_download=True)
        print(f"Re-downloaded to: {path}")
        source_dir = Path(path)
        source_items = list(source_dir.iterdir()) if source_dir.exists() else []
        if len(source_items) == 0:
            raise RuntimeError(
                f"Downloaded path is still empty after force download: {source_dir}"
            )

    # Copy files to data directory if they're in a cache location.
    # Use copy (not move) so Kaggle cache remains intact for future runs.
    if os.path.abspath(path) != os.path.abspath(output_dir):
        print(f"Copying files from {path} to {output_dir}")
        copied_count = 0
        for item in source_items:
            src = item
            dst = Path(output_dir) / item.name
            if dst.exists():
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()

            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            copied_count += 1
        print(f"Copied {copied_count} item(s)")

    output_items = list(Path(output_dir).iterdir())
    if len(output_items) == 0:
        raise RuntimeError(f"Output directory is empty after copy: {output_dir}")
    
    print(f"Dataset ready in: {os.path.abspath(output_dir)}")
    return os.path.abspath(output_dir)

if __name__ == "__main__":
    # Dataset used in pkdarabi/traffic-signs-detection-using-yolov8 kernel
    dataset_id = "pkdarabi/cardetection"

    script_dir = Path(__file__).parent
    data_dir = script_dir.parent / "data"

    # Skip if already downloaded
    if any(data_dir.iterdir()) if data_dir.exists() else False:
        print(f"Dataset already exists at: {data_dir.absolute()}")
    else:
        dataset_path = download_dataset(dataset_id)
        print(f"\n✓ Dataset ready at: {dataset_path}")
