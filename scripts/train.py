#!/usr/bin/env python3
"""
YOLOv8 Training Script for Traffic Sign Detection

Author: Sevendi Eldrige Rifki Poluan
Year: 2026
"""

import os
import argparse
from pathlib import Path
import shutil
from ultralytics import YOLO
import yaml

# Configure YOLO to use models/pretrained/ for base model downloads
script_dir = Path(__file__).parent
project_root = script_dir.parent
pretrained_dir = project_root / "models" / "pretrained"
pretrained_dir.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_HOME"] = str(pretrained_dir)

def create_dataset_yaml(dataset_path: str, yaml_path: str = "dataset.yaml"):
    """
    Create YOLO dataset.yaml configuration file
    
    Args:
        dataset_path: Path to dataset root directory
        yaml_path: Output path for dataset.yaml
    """
    dataset_root = Path(dataset_path).resolve()
    source_yaml = dataset_root / "data.yaml"

    if source_yaml.exists():
        with open(source_yaml, 'r') as f:
            src_cfg = yaml.safe_load(f) or {}

        dataset_config = {
            'path': str(dataset_root),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': int(src_cfg.get('nc', 0)),
            'names': src_cfg.get('names', []),
        }
    else:
        dataset_config = {
            'path': str(dataset_root),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': 1,
            'names': ['object'],
        }

    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    print(f"✓ Dataset config created: {yaml_path}")


def train_model(
    dataset_yaml: str = "dataset.yaml",
    model_size: str = "m",  # n, s, m, l, x
    epochs: int = 100,
    imgsz: int = 640,
    batch_size: int = 16,
    device: str = "mps",  # mps, cpu, 0, 1, ...
    workers: int = 8,
    max_det: int = 300,
    plots: bool = True,
    resume: bool = False,
    weights: str | None = None,
):
    """
    Train YOLOv8 model
    
    Args:
        dataset_yaml: Path to dataset.yaml
        model_size: Model size (nano, small, medium, large, xlarge)
        epochs: Number of training epochs
        imgsz: Image size
        batch_size: Batch size
        device: Device selector (mps, cpu, 0, 1, ...)
        workers: Number of dataloader workers
        max_det: Maximum detections per image during validation
        plots: Save training/validation plots
    """
    
    if resume:
        if not weights:
            raise ValueError("When using --resume, please provide --weights path/to/last.pt")

        ckpt = Path(weights).expanduser().resolve()
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

        print(f"Resuming training from checkpoint: {ckpt}")
        model = YOLO(str(ckpt))
        results = model.train(resume=str(ckpt))
    else:
        # Initialize model
        print(f"Loading YOLOv8{model_size.upper()} model...")
        model = YOLO(f"yolov8{model_size}.pt")

        # Train model
        print(f"Starting training with {epochs} epochs...")
        results = model.train(
            data=dataset_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            workers=workers,
            max_det=max_det,
            plots=plots,
            patience=20,  # Early stopping patience
            save=True,
            project="models",
            name="traffic_signs",
            pretrained=True,
            augment=True,
            flipud=0.5,
            fliplr=0.5,
            mosaic=1.0,
            degrees=10,
            translate=0.1,
            scale=0.5,
        )
    
    print("✓ Training completed!")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for traffic sign detection")
    parser.add_argument("--dataset", type=str, default="../data/car", help="Dataset path")
    parser.add_argument("--yaml", type=str, default="dataset.yaml", help="Dataset yaml path")
    parser.add_argument("--model", type=str, default="m", help="Model size: n, s, m, l, x")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default="mps", help="Device: mps, cpu, 0, 1, ...")
    parser.add_argument("--workers", type=int, default=8, help="Data loader workers")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per image in validation")
    parser.add_argument("--resume", action="store_true", help="Resume from a previous checkpoint")
    parser.add_argument("--weights", type=str, default=None, help="Checkpoint path (use last.pt for resume)")
    parser.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable training plots (use --no-plots to disable)",
    )
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = (script_dir / dataset_path).resolve()

    yaml_path = Path(args.yaml)
    if not yaml_path.is_absolute():
        yaml_path = (script_dir / yaml_path).resolve()

    # Create dataset yaml
    create_dataset_yaml(str(dataset_path), str(yaml_path))
    
    # Train model
    train_model(
        dataset_yaml=str(yaml_path),
        model_size=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        max_det=args.max_det,
        plots=args.plots,
        resume=args.resume,
        weights=args.weights,
    )


if __name__ == "__main__":
    main()
