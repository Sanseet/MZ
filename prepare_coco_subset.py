import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=2000,
                        help="Number of training images")
    parser.add_argument("--n-val", type=int, default=500,
                        help="Number of validation images")
    parser.add_argument("--classes", nargs="+", default=None,
                        help="Optional list of classes "
                             "Default = all 80 COCO classes.")
    parser.add_argument("--out", default="./coco_subset",
                        help="Output directory")
    args = parser.parse_args()

    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
        import fiftyone.utils.yolo as fouy
    except ImportError:
        print("Install fiftyone first:")
        print("    pip install fiftyone")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/2] Downloading {args.n_train} training images...")
    train_ds = foz.load_zoo_dataset(
        "coco-2017",
        split="train",
        label_types=["detections"],
        classes=args.classes,
        max_samples=args.n_train,
        shuffle=True,
        dataset_name="coco_train_subset",
    )

    print(f"\n[2/2] Downloading {args.n_val} validation images...")
    val_ds = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        label_types=["detections"],
        classes=args.classes,
        max_samples=args.n_val,
        shuffle=True,
        dataset_name="coco_val_subset",
    )

    print("\nExporting to YOLO format...")
    train_ds.export(
        export_dir=str(out / "train"),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        split="train",
    )
    val_ds.export(
        export_dir=str(out / "val"),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        split="val",
    )

    import yaml
    with open(out / "train" / "dataset.yaml") as f:
        train_meta = yaml.safe_load(f)

    names = train_meta.get("names", {})
    if isinstance(names, dict):
        names_list = [names[i] for i in sorted(names.keys())]
    else:
        names_list = list(names)

    data_yaml = {
        "path": str(out.resolve()),
        "train": "train/images/train",
        "val": "val/images/val",
        "names": names_list,
    }
    with open(out / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"\nDone. Dataset ready at: {out.resolve()}")
    print(f"Classes ({len(names_list)}): {names_list[:10]}{'...' if len(names_list) > 10 else ''}")
    print(f"\nUse this in training:  data='{(out / 'data.yaml').resolve()}'")


if __name__ == "__main__":
    main()
