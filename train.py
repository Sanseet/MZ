"""
Model Z (Baseline + CAB + SK) on a COCO subset.

Hardware (RTX 3050 4GB):
  - imgsz 416
  - batch 8  
  - mixed precision (amp=True) for memory savings

Usage:
    python train.py --data ./coco_subset/data.yaml --epochs 30

For a baseline comparison (no CAB/SK), run with --baseline.
"""

import argparse
from pathlib import Path

import ultralytics.nn.tasks as _tasks
import ultralytics.nn.modules as _modules
from modules import ContextAttentionBlock, SKAttention

_tasks.ContextAttentionBlock = ContextAttentionBlock
_tasks.SKAttention = SKAttention
_modules.ContextAttentionBlock = ContextAttentionBlock
_modules.SKAttention = SKAttention

from ultralytics import YOLO   


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--baseline", action="store_true",
                        help="Train vanilla YOLO baseline (no CAB/SK) for comparison")
    parser.add_argument("--name", default=None,
                        help="Run name (default: auto)")
    parser.add_argument("--device", default=0,
                        help="CUDA device id or 'cpu'")
    args = parser.parse_args()

    if args.baseline:
        model_cfg = "yolov8n.pt"            
        run_name = args.name or "yolobaseline"
    else:
        model_cfg = "yolobaseline_modelz.yaml"  
        run_name = args.name or "model_z"

    print(f"\n{'='*60}")
    print(f"Training: {run_name}")
    print(f"Config:   {model_cfg}")
    print(f"Data:     {args.data}")
    print(f"Imgsz={args.imgsz}  Batch={args.batch}  Epochs={args.epochs}")
    print(f"{'='*60}\n")

    model = YOLO(model_cfg)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=run_name,
        amp=True,               
        cache=False,             
        workers=2,              
        patience=10,            
        plots=True,             
        save=True,
    )

    print("\n" + "="*60)
    print("Training complete.")
    print(f"Best weights: {results.save_dir}/weights/best.pt")
    print(f"Metrics file: {results.save_dir}/results.csv")
    print("="*60)


if __name__ == "__main__":
    main()
