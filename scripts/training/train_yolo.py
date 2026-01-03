#!/usr/bin/env python3
"""
YOLOv11 Training Script for X-Marker Detection

Usage:
    python train_yolo.py --epochs 100 --batch 16 --imgsz 320
"""

from ultralytics import YOLO
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv11 for X-marker detection')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--imgsz', type=int, default=320, help='Image size (320x240)')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='Pretrained model (yolo11n/s/m/l/x)')
    parser.add_argument('--device', type=int, default=0, help='CUDA device (0 for GPU, -1 for CPU)')
    parser.add_argument('--workers', type=int, default=8, help='Number of workers')
    args = parser.parse_args()

    # Check if data.yaml exists
    data_yaml = 'data/dataset_improved/data.yaml'
    if not os.path.exists(data_yaml):
        print(f"Error: {data_yaml} not found!")
        print("Make sure you are running this script from the repository root.")
        return

    # Load pretrained model
    print(f"\nLoading model: {args.model}")
    model = YOLO(args.model)

    # Train model
    print(f"\nStarting training with {args.epochs} epochs...")
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name='x_marker_detection',
        project='models/training_results',
        device=args.device,
        workers=args.workers,
        patience=20,           # Early stopping patience
        save=True,             # Save checkpoints
        save_period=10,        # Save every 10 epochs
        verbose=True,
        plots=True,            # Save training plots
        val=True,              # Validate during training
    )

    # Print training results
    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)
    print(f"Best model saved to: {results.save_dir}/weights/best.pt")
    print(f"Last model saved to: {results.save_dir}/weights/last.pt")

    # Validate best model
    print("\nValidating best model...")
    metrics = model.val()
    print(f"\nValidation Metrics:")
    print(f"  mAP50:     {metrics.box.map50:.4f}")
    print(f"  mAP50-95:  {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")

    # Export model (optional)
    # print("\nExporting model to TorchScript...")
    # model.export(format='torchscript')

    print("\nDone! Check models/training_results/ for results.")


if __name__ == '__main__':
    main()
