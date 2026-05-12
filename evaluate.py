import argparse
import time
from pathlib import Path

import torch

import ultralytics.nn.tasks as _tasks
import ultralytics.nn.modules as _modules
from modules import ContextAttentionBlock, SKAttention
_tasks.ContextAttentionBlock = ContextAttentionBlock
_tasks.SKAttention = SKAttention
_modules.ContextAttentionBlock = ContextAttentionBlock
_modules.SKAttention = SKAttention

from ultralytics import YOLO   


def measure_fps(model, imgsz=416, n_warmup=10, n_iter=100, device="cuda:0"):
    model.model.eval()
    model.model.to(device)
    x = torch.randn(1, 3, imgsz, imgsz, device=device)

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model.model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_iter):
            _ = model.model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()

    return n_iter / (t1 - t0)


def count_gflops(model, imgsz=416):
    try:
        info = model.info(detailed=False, verbose=False)
        if isinstance(info, tuple) and len(info) >= 4:
            return float(info[3])
    except Exception:
        pass
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tag", default=None,
                        help="Optional name printed at top of report")
    args = parser.parse_args()

    model = YOLO(args.weights)
    tag = args.tag or Path(args.weights).parent.parent.name

    print(f"\n[Eval] Running validation on {args.data}...")
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=8,
        device=args.device,
        save_json=True,
        plots=True,
    )

    mp = float(metrics.box.mp)
    mr = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    f1 = 2 * mp * mr / (mp + mr + 1e-9)

    ap_small = ar_small = None
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        save_dir = Path(metrics.save_dir)
        pred_json = save_dir / "predictions.json"

        ann_candidates = [
            Path.home() / "fiftyone" / "coco-2017" / "raw" / "instances_val2017.json",
            Path(args.data).parent / "annotations" / "instances_val2017.json",
        ]
        ann_json = next((p for p in ann_candidates if p.exists()), None)

        if ann_json and pred_json.exists():
            coco_gt = COCO(str(ann_json))
            coco_dt = coco_gt.loadRes(str(pred_json))
            ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
            ev.evaluate(); ev.accumulate(); ev.summarize()
            ap_small = float(ev.stats[3])
            ar_small = float(ev.stats[9])
        else:
            print(f"\n[Note] No COCO annotations or predictions JSON found.")
            print(f"       Annotations expected at: {ann_candidates[0]}")
            print(f"       Predictions expected at: {pred_json}")
    except ImportError:
        print("\n[Note] Install pycocotools for APsmall/ARsmall:")
        print("       pip install pycocotools")
    except Exception as e:
        print(f"\n[Note] Could not compute APsmall/ARsmall: {e}")

    print(f"\n[Eval] Measuring FPS at imgsz={args.imgsz}...")
    fps = measure_fps(model, imgsz=args.imgsz, device=args.device)
    gflops = count_gflops(model, imgsz=args.imgsz)

    print("\n" + "=" * 64)
    print(f"RESULTS for: {tag}")
    print("=" * 64)
    print("  [Table 6.1] Detection performance:")
    print(f"    mAP@0.5            : {map50*100:6.2f}%")
    print(f"    mAP@0.5:0.95       : {map50_95*100:6.2f}%")
    if ap_small is not None:
        print(f"    AP_small (<32px)   : {ap_small*100:6.2f}%")
        print(f"    AR_small (<32px)   : {ar_small*100:6.2f}%")
    else:
        print(f"    AP_small / AR_small: (install pycocotools to compute)")
    print()
    print("  [Table 6.2] Precision/Recall/F1:")
    print(f"    Precision          : {mp*100:6.2f}%")
    print(f"    Recall             : {mr*100:6.2f}%")
    print(f"    F1 Score           : {f1*100:6.2f}%")
    print()
    print("  [Table 6.3] Efficiency:")
    if gflops is not None:
        print(f"    GFLOPs             : {gflops:6.2f}")
    print(f"    FPS (imgsz={args.imgsz})  : {fps:6.1f}")
    print("=" * 64)
    print(f"\nResults dir: {metrics.save_dir}\n")


if __name__ == "__main__":
    main()
