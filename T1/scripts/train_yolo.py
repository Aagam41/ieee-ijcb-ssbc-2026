"""
Train YOLO detector for sclera bounding box detection.

First prepares YOLO-format data from raw datasets, then trains the
YOLO model, and logs training details to CSV.

Usage:
    # Prepare YOLO data + train in one step
    python scripts/train_yolo.py \
        --data-root /path/to/datasets \
        --datasets masd_1 sbvpi syncroi_1 \
        --yolo-model yolov8n.pt \
        --epochs 100 \
        --output-dir runs/yolo

    # Or use pre-prepared YOLO data
    python scripts/train_yolo.py \
        --data-yaml yolo_dataset/data.yaml \
        --yolo-model yolov8n.pt \
        --epochs 100 \
        --output-dir runs/yolo

Output:
    <output-dir>/
        weights/
            best.pt
            last.pt
        train_log.csv
        data.yaml
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from data.datasets import _REGISTRY
from data.preprocessing import derive_box_from_mask


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLO for sclera box detection.")
    p.add_argument("--data-root", help="Root folder with raw datasets.")
    p.add_argument("--datasets", nargs="+", choices=list(_REGISTRY.keys()),
                    default=["masd_1", "sbvpi", "syncroi_1"])
    p.add_argument("--data-yaml", help="Pre-existing data.yaml (skip data prep).")
    p.add_argument("--yolo-model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--output-dir", default="runs/yolo")
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--copy-images", action="store_true",
                    help="Copy images instead of symlinking.")
    return p.parse_args()


def _resolve_ds_root(base: Path, ds_name: str) -> Path:
    candidates = [
        base / ds_name,
        base / ds_name.lower(),
        base / ds_name.upper(),
    ]
    for c in candidates:
        if c.is_dir():
            return c
    target_lower = ds_name.lower()
    for child in base.iterdir():
        if child.is_dir() and child.name.lower() == target_lower:
            return child
    raise FileNotFoundError(
        f"Dataset directory for {ds_name!r} not found under {base}. "
        f"Tried: {[str(c) for c in candidates]}"
    )


def prepare_yolo_data(
    data_root: str,
    datasets: list[str],
    output_dir: str,
    val_split: float,
    seed: int,
    copy_images: bool,
) -> str:
    """Convert mask datasets to YOLO bbox format and return path to data.yaml."""
    out = Path(output_dir)
    rng = random.Random(seed)
    all_pairs: list[tuple[str, str, str]] = []  # (dataset, img_path, mask_path)

    for ds_name in datasets:
        cls = _REGISTRY[ds_name]
        try:
            ds_root = _resolve_ds_root(Path(data_root), ds_name)
        except FileNotFoundError:
            print(f"Warning: {ds_name} not found under {data_root}, skipping")
            continue
        ds = cls(root=str(ds_root), augment=False)
        for img_path, mask_path in ds.pairs:
            all_pairs.append((ds_name, img_path, mask_path))
        print(f"  {ds_name}: {len(ds.pairs)} samples")

    if not all_pairs:
        raise RuntimeError(f"No data found under {data_root}")

    rng.shuffle(all_pairs)
    n_val = max(1, int(len(all_pairs) * val_split))
    val_pairs = all_pairs[:n_val]
    train_pairs = all_pairs[n_val:]

    for split, items in [("train", train_pairs), ("val", val_pairs)]:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for _ds_name, img_path, mask_path in items:
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                continue
            H, W = img.shape[:2]
            box = derive_box_from_mask((mask > 127).astype(np.uint8))
            if box is None:
                continue
            stem = Path(img_path).stem
            dst_img = out / "images" / split / f"{stem}.jpg"
            dst_lbl = out / "labels" / split / f"{stem}.txt"

            if copy_images:
                shutil.copy(img_path, dst_img)
            else:
                if dst_img.exists() or dst_img.is_symlink():
                    dst_img.unlink()
                try:
                    dst_img.symlink_to(Path(img_path).resolve())
                except OSError:
                    shutil.copy(img_path, dst_img)

            x0, y0, x1, y1 = box
            cx = (x0 + x1) / 2.0 / W
            cy = (y0 + y1) / 2.0 / H
            bw = (x1 - x0) / W
            bh = (y1 - y0) / H
            dst_lbl.write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "sclera_bbox"},
        "nc": 1,
    }
    yaml_path = out / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    print(f"YOLO data prepared: {len(train_pairs)} train, {len(val_pairs)} val -> {out}")
    return str(yaml_path)


def main() -> None:  # noqa: C901
    args = parse_args()
    out_dir = Path(args.output_dir)

    # Prepare or locate data.yaml.
    if args.data_yaml:
        data_yaml = args.data_yaml
    elif args.data_root:
        data_yaml = prepare_yolo_data(
            args.data_root, args.datasets, str(out_dir),
            args.val_split, args.seed, args.copy_images,
        )
    else:
        raise ValueError("Provide --data-root or --data-yaml")

    # Train.
    print(f"Training YOLO {args.yolo_model} ...")
    t_start = time.time()
    yolo = YOLO(args.yolo_model)

    results = yolo.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
    )
    t_elapsed = time.time() - t_start

    best_path = out_dir / "weights" / "best.pt"
    print(f"Training completed in {t_elapsed:.1f}s. Best weights: {best_path}")

    # Log training meta data.
    log_path = out_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "value"])
        w.writerow(["yolo_model", args.yolo_model])
        w.writerow(["epochs", args.epochs])
        w.writerow(["imgsz", args.imgsz])
        w.writerow(["batch", args.batch])
        w.writerow(["device", args.device])
        w.writerow(["data_yaml", data_yaml])
        w.writerow(["training_time_sec", round(t_elapsed, 2)])
        w.writerow(["timestamp_start", time.strftime("%Y-%m-%d %H:%M:%S",
                     time.localtime(t_start))])
        w.writerow(["timestamp_end", time.strftime("%Y-%m-%d %H:%M:%S",
                     time.localtime(time.time()))])

    print(f"Training log saved to {log_path}")


if __name__ == "__main__":
    main()
