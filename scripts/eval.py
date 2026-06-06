#!/usr/bin/env python3
"""
Evaluation script for traffic sign detection using trained YOLOv8 model.
Generates confusion matrix, PR curve, F1 curve, and per-class metrics.

Author: Sevendi Eldrige Rifki Poluan
Year: 2026
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def evaluate(
    model_path: str,
    dataset_yaml: str = "dataset.yaml",
    split: str = "test",
    device: str = "mps",
    max_det: int = 300,
    output_name: str | None = None,
):
    """
    Evaluate a trained YOLOv8 model and generate analysis reports.

    Args:
        model_path: Path to trained model weights (.pt file)
        dataset_yaml: Path to dataset.yaml
        split: Dataset split to evaluate on ('val' or 'test')
        device: Device to run on (mps, cpu, 0, 1, ...)
        max_det: Maximum detections per image
        output_name: Output folder name under models/. Defaults to <model_dir>_eval
    """
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    # Default output name derived from the model's parent run folder
    if output_name is None:
        run_dir = model_path.parent.parent  # .../models/traffic_signs4
        output_name = run_dir.name + "_eval"

    project_root = Path(__file__).parent.parent

    print(f"Model    : {model_path}")
    print(f"Dataset  : {dataset_yaml}")
    print(f"Split    : {split}")
    print(f"Device   : {device}")
    print(f"Output   : models/{output_name}")

    model = YOLO(str(model_path))

    results = model.val(
        data=dataset_yaml,
        split=split,
        device=device,
        max_det=max_det,
        plots=True,
        project=str(project_root / "models"),
        name=output_name,
    )

    print("\n=== Results ===")
    print(f"mAP50     : {results.box.map50:.4f}")
    print(f"mAP50-95  : {results.box.map:.4f}")
    print(f"Precision : {results.box.mp:.4f}")
    print(f"Recall    : {results.box.mr:.4f}")
    print(f"\nReports saved to: models/{output_name}/")

    return results


def main():
    script_dir = Path(__file__).parent
    default_yaml = str(script_dir / "dataset.yaml")

    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 model and generate analysis reports")
    parser.add_argument("--model", type=str, required=True, help="Path to model weights (.pt file)")
    parser.add_argument("--yaml", type=str, default=default_yaml, help="Dataset yaml path")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split to evaluate on")
    parser.add_argument("--device", type=str, default="mps", help="Device: mps, cpu, 0, 1, ...")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per image")
    parser.add_argument("--name", type=str, default=None, help="Output folder name (default: <run>_eval)")

    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        dataset_yaml=args.yaml,
        split=args.split,
        device=args.device,
        max_det=args.max_det,
        output_name=args.name,
    )


if __name__ == "__main__":
    main()
