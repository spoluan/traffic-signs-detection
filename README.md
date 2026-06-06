# Traffic Sign Detection with YOLOv8

Real-time traffic sign detection using YOLOv8 for autonomous vehicles and intelligent transportation systems.

**Author:** Sevendi Eldrige Rifki Poluan  
**Date:** June 2026

## Features

- Real-time traffic sign detection
- For autonomous vehicle integration
- Easy training pipeline with custom datasets
- Webcam inference support
- Evaluation metrics

## Project Structure

```
traffic-signs-detection/
├── assets/                  # Documentation assets
│   └── class-samples/       # Class-wise prediction samples
├── data/                    # Dataset directory
├── models/                  # Trained models
│   ├── pretrained/         # Base YOLOv8 models (auto-downloaded)
│   ├── traffic_signs/      # Your trained models
│   └── ...
├── scripts/                 # Training and inference scripts
│   ├── download_dataset.py
│   ├── train.py
│   ├── eval.py
│   └── infer.py
├── results/                 # Inference results (ignored by git)
├── .gitignore              # Git ignore file (excludes models, data, results)
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU acceleration, optional)
- Tested on: Mac M4 Pro with 48GB RAM (uses Metal Performance Shaders for GPU acceleration)

### Setup

1. Clone/open this project in VS Code
2. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

**Recommended settings:**
```bash
cd scripts
python train.py --model m --epochs 100 --batch 32 --device mps --workers 4 --max-det 100 --no-plots
```

- `--device mps`: Uses Metal GPU acceleration
- `--batch 32`: Safe for 48GB RAM
- `--model m`: Medium model trains fast on M4 Pro
- `--epochs 100`: Good balance for convergence
- `--workers 4`: Stable data loading on macOS
- `--max-det 100`: Reduces validation NMS workload
- `--no-plots`: Faster training with less disk I/O

If running out of memory, reduce batch size:
```bash
python train.py --model m --epochs 100 --batch 16 --device mps --workers 2 --max-det 100 --no-plots
```

### 1. Download Dataset

Edit `scripts/download_dataset.py` to specify your dataset, or use the default:

```python
dataset_id = "pkdarabi/cardetection"
```

Then run:
```bash
cd scripts
python download_dataset.py
```

### 2. Train Model

```bash
cd scripts
python train.py --model m --epochs 100 --batch 16 --workers 4 --max-det 100 --no-plots
```

**Note:** Base YOLOv8 models (yolov8m.pt, yolov8s.pt, etc.) are automatically downloaded to `models/pretrained/` on first use—no manual download needed. Trained models are saved to `models/traffic_signs/` (or your specified `--name`).

### Resume Interrupted Training

If training is interrupted (for example, process killed due to memory pressure), resume from the last checkpoint:

```bash
python scripts/train.py --resume --weights models/traffic_signs/weights/last.pt
```

Use the matching run directory name (e.g. `models/traffic_signs/weights/last.pt`).

**Arguments:**
- `--model`: Model size (n/small, s/small, m/medium, l/large, x/xlarge)
- `--epochs`: Number of training epochs
- `--batch`: Batch size
- `--imgsz`: Input image size
- `--device`: Device selector (`mps`, `cpu`, or CUDA device id)
- `--workers`: Number of dataloader workers
- `--max-det`: Maximum detections per image during validation
- `--resume`: Resume training from a previous checkpoint
- `--weights`: Checkpoint path (typically `.../weights/last.pt`) used with `--resume`
- `--plots` / `--no-plots`: Enable or disable plot generation

### 3. Run Inference

**On a single image:**
```bash
python scripts/infer.py --model models/traffic_signs/weights/best.pt --source path/to/image.jpg
```

**On the entire test set (folder):**
```bash
python scripts/infer.py --model models/traffic_signs/weights/best.pt --source data/car/test/images
```

**On a video file:**
```bash
python scripts/infer.py --model models/traffic_signs/weights/best.pt --source path/to/video.mp4
```

**On webcam (real-time):**
```bash
python scripts/infer.py --model models/traffic_signs/weights/best.pt --webcam
```

Results are saved to `results/detections/`.

### 4. Evaluate Model

Generate analysis reports (confusion matrix, PR curve, F1 curve, per-class metrics) from a trained model:

**On the test split (recommended):**
```bash
python scripts/eval.py --model models/traffic_signs/weights/best.pt --split test
```

**On the validation split:**
```bash
python scripts/eval.py --model models/traffic_signs/weights/best.pt --split val
```

Reports are saved to `models/<run>_eval/` (e.g. `models/traffic_signs_eval/`).

**Arguments:**
- `--model`: Path to trained model weights (`.pt` file)
- `--split`: Dataset split to evaluate on (`test` or `val`, default: `test`)
- `--device`: Device selector (`mps`, `cpu`, or CUDA device id)
- `--max-det`: Maximum detections per image
- `--name`: Custom output folder name (default: `<run>_eval`)

**`--device` options:**
- `mps` — Apple Silicon GPU (M1/M2/M3/M4) — use this on Mac
- `cpu` — CPU only
- `0` — First NVIDIA CUDA GPU
- `0,1` — Multiple NVIDIA GPUs

### Class-Wise Prediction Samples

One representative prediction image per detected class from the test set (saved in `assets/class-samples/`).

| Class | Sample |
|---|---|
| Green Light | ![Green Light](assets/class-samples/class-0.jpg) |
| Red Light | ![Red Light](assets/class-samples/class-1.jpg) |
| Speed Limit 100 | ![Speed Limit 100](assets/class-samples/class-3.jpg) |
| Speed Limit 110 | ![Speed Limit 110](assets/class-samples/class-4.jpg) |
| Speed Limit 120 | ![Speed Limit 120](assets/class-samples/class-5.jpg) |
| Speed Limit 20 | ![Speed Limit 20](assets/class-samples/class-6.jpg) |
| Speed Limit 30 | ![Speed Limit 30](assets/class-samples/class-7.jpg) |
| Speed Limit 40 | ![Speed Limit 40](assets/class-samples/class-8.jpg) |
| Speed Limit 50 | ![Speed Limit 50](assets/class-samples/class-9.jpg) |
| Speed Limit 60 | ![Speed Limit 60](assets/class-samples/class-10.jpg) |
| Speed Limit 70 | ![Speed Limit 70](assets/class-samples/class-11.jpg) |
| Speed Limit 80 | ![Speed Limit 80](assets/class-samples/class-12.jpg) |
| Speed Limit 90 | ![Speed Limit 90](assets/class-samples/class-13.jpg) |
| Stop | ![Stop](assets/class-samples/class-14.jpg) |

## Training Results

The model was trained with the following settings:

| Parameter | Value |
|---|---|
| Model | YOLOv8m (medium) |
| Epochs | 32 |
| Batch size | 8 |
| Image size | 640 |
| Device | MPS (Apple Silicon) |
| Workers | 0 |
| Max detections | 100 |
| Optimizer | Auto |
| Early stopping patience | 20 |
| Augmentation | Enabled |
| AMP (mixed precision) | Enabled |

### Evaluation Metrics (Test Set)

| Metric | Score |
|---|---|
| **mAP50** | 92.49% |
| **mAP50-95** | 77.99% |
| **Precision** | 83.78% |
| **Recall** | 91.57% |

### Analysis

Strong performance suitable for real-world deployment, achieved with only 32 epochs (set low for experimentation — the model has not fully converged and can still improve significantly with more training):

- **mAP50 of 92.49%** — Correctly detects and localizes traffic signs in over 92% of cases at a standard IoU threshold, competitive with state-of-the-art detectors on similar datasets.
- **Recall of 91.57%** — Misses fewer than 9% of actual traffic signs. In autonomous vehicle contexts, high recall is critical since failing to detect a stop sign or red light is far more dangerous than a false positive.
- **Precision of 83.78%** — About 16% of detections are false positives, which is an acceptable trade-off given the high recall. A confidence threshold can be tuned to balance precision and recall for specific deployment needs.
- **mAP50-95 of 77.99%** — Reflects accurate bounding box localization across strict IoU thresholds (0.5 to 0.95). The gap between mAP50 and mAP50-95 is expected and typical for traffic sign detectors.

The model is **production-ready for assisted driving and intelligent transportation systems**. For safety-critical autonomous driving, it is recommended to combine this model with redundant sensor inputs (e.g. LiDAR, radar) and deploy on hardware with real-time inference capability (NVIDIA Jetson, TensorRT).

### Analysis Plots

**Confusion Matrix**
![Confusion Matrix](assets/eval/confusion_matrix.png)

**Confusion Matrix (Normalized)**
![Confusion Matrix Normalized](assets/eval/confusion_matrix_normalized.png)

**Precision-Recall Curve**
![PR Curve](assets/eval/PR_curve.png)

**F1 Curve**
![F1 Curve](assets/eval/F1_curve.png)

**Precision Curve**
![P Curve](assets/eval/P_curve.png)

**Recall Curve**
![R Curve](assets/eval/R_curve.png)

**Validation Batch Predictions**

| Labels | Predictions |
|---|---|
| ![Batch 0 Labels](assets/eval/val_batch0_labels.jpg) | ![Batch 0 Predictions](assets/eval/val_batch0_pred.jpg) |
| ![Batch 1 Labels](assets/eval/val_batch1_labels.jpg) | ![Batch 1 Predictions](assets/eval/val_batch1_pred.jpg) |
| ![Batch 2 Labels](assets/eval/val_batch2_labels.jpg) | ![Batch 2 Predictions](assets/eval/val_batch2_pred.jpg) |

## Dataset

This project uses the **Car Detection** dataset by pkdarabi from Kaggle (used in the traffic signs detection kernel):

- **Source**: [pkdarabi/cardetection](https://www.kaggle.com/datasets/pkdarabi/cardetection)
- Already formatted in YOLO format (no conversion needed)
- Download it by running `python scripts/download_dataset.py`
- The script validates that downloaded files exist before copying
- If Kaggle cache is stale/empty, it retries with force download automatically
- Files are copied from cache to `data/` (cache is not moved/deleted)

## YOLO Model Selection

| Model | Speed | Accuracy | Size | Recommended For |
|-------|-------|----------|------|-----------------|
| YOLOv8n | Fastest | Lower | 3.2MB | Mobile/Edge devices |
| YOLOv8s | Fast | Good | 11MB | **Starting point** |
| YOLOv8m | Balanced | Better | 26MB | **Recommended** |
| YOLOv8l | Slower | Very Good | 52MB | High accuracy needs |
| YOLOv8x | Slowest | Best | 135MB | Maximum accuracy |

**Recommendation for traffic signs:** Start with `m` (medium) - good balance of speed and accuracy.

## Performance Optimization for Autonomous Vehicles

### Export for Edge Deployment

```python
from ultralytics import YOLO

model = YOLO("models/traffic_signs/weights/best.pt")

# Export to ONNX (faster inference)
model.export(format="onnx")

# Export to TensorRT (GPU optimization)
model.export(format="engine")  # Requires CUDA

# Export to CoreML (Apple devices)
model.export(format="coreml")
```

### Real-time Performance Tips

1. **Reduce input size**: Use `imgsz=480` or smaller
2. **Batch processing**: Process multiple frames in one batch
3. **GPU inference**: Use CUDA-enabled GPU
4. **Model quantization**: Use `int8` quantization for faster inference

## Troubleshooting

**Dataset not downloading?**
- Check Kaggle API credentials: `~/.kaggle/kaggle.json`
- Ensure dataset ID is correct in `download_dataset.py`
- If cache is empty, rerun `python scripts/download_dataset.py` and it will force re-download

**Out of memory (OOM)?**
- Reduce batch size: `--batch 8`
- Reduce image size: `--imgsz 416`
- Use smaller model: `--model s`
- Resume from saved checkpoint after interruption: `python scripts/train.py --resume --weights models/traffic_signs/weights/last.pt`

**NMS time limit warnings during validation?**
- Lower validation workload: `--max-det 100`
- Reduce loader overhead on macOS: `--workers 2`
- Disable plots for less overhead: `--no-plots`
- If still slow, reduce image size: `--imgsz 512` or `--imgsz 416`

**Low accuracy?**
- Increase epochs: `--epochs 150`
- Use data augmentation (enabled by default)
- Check dataset quality and label consistency

## References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Traffic Sign Detection Benchmarks](https://paperswithcode.com/task/traffic-sign-detection)
- [Autonomous Vehicle Vision Systems](https://arxiv.org/abs/2203.04373)
- **YOLOv8 Paper**: Ultralytics YOLOv8 - Real-Time Object Detection (2023) - [GitHub](https://github.com/ultralytics/ultralytics)
- **Original YOLO Series**: Redmon et al. "You Only Look Once: Unified, Real-Time Object Detection" (2015) - [arXiv](https://arxiv.org/abs/1506.02640)

## License

This project uses YOLOv8 which is licensed under AGPL-3.0.