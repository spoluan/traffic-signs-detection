#!/usr/bin/env python3
"""
Inference script for traffic sign detection using trained YOLOv8 model

Author: Sevendi Eldrige Rifki Poluan
Year: 2026
"""

import argparse
import cv2
from pathlib import Path
from ultralytics import YOLO


def run_inference(model_path: str, source, conf_threshold: float = 0.5, save_results: bool = True, device: str = "cpu"):
    """
    Run inference on image(s) or video
    
    Args:
        model_path: Path to trained YOLO model (.pt file)
        source: Image, video, or directory path (or webcam with source=0)
        conf_threshold: Confidence threshold for detections
        save_results: Whether to save results
        device: Device to run on (mps, cpu, 0, 1, ...)
    """
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    print(f"Running inference on: {source}")
    
    # Run inference
    results = model.predict(
        source=source,
        conf=conf_threshold,
        save=save_results,
        project="results",
        name="detections",
        line_width=2,
        device=device,
    )
    
    # Print results
    print(f"\n{'='*50}")
    print(f"Inference complete! Found {len(results)} results")
    print(f"{'='*50}")
    
    for i, result in enumerate(results):
        if len(result.boxes) > 0:
            print(f"\nImage {i}: {len(result.boxes)} detections")
            for box in result.boxes:
                print(f"  - Class: {result.names[int(box.cls)]} | Confidence: {box.conf.item():.2f}")
    
    if save_results:
        print(f"\nResults saved to: results/detections")
    
    return results


def run_webcam(model_path: str, conf_threshold: float = 0.5, device: str = "cpu"):
    """
    Run real-time inference on webcam feed
    
    Args:
        model_path: Path to trained YOLO model
        conf_threshold: Confidence threshold
        device: Device to run on (mps, cpu, 0, 1, ...)
    """
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    print("Starting webcam (press 'q' to exit)...")
    model.to(device)
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Cannot read frame")
            break
        
        # Run inference
        results = model(frame, conf=conf_threshold)
        annotated_frame = results[0].plot()
        
        # Display
        cv2.imshow("Traffic Sign Detection - Press 'q' to exit", annotated_frame)
        
        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed")


def main():
    parser = argparse.ArgumentParser(description="Run inference with trained YOLOv8 model")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.pt)")
    parser.add_argument("--source", type=str, default="0", help="Image/video path or 0 for webcam")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--webcam", action="store_true", help="Use webcam as input")
    parser.add_argument("--save", action="store_true", default=True, help="Save results")
    parser.add_argument("--device", type=str, default="mps", help="Device: mps, cpu, 0, 1, ...")
    
    args = parser.parse_args()
    
    if args.webcam or args.source == "0":
        run_webcam(args.model, args.conf, args.device)
    else:
        run_inference(args.model, args.source, args.conf, args.save, args.device)


if __name__ == "__main__":
    main()
