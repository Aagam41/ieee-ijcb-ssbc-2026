"""
Pre-process raw datasets into ready-to-train .pt files.

For each sample: resize + pad image and mask to square (no augment, no
normalise), derive box + points from the resized mask, and save as a
single .pt file. Training can then load these pre-processed tensors
directly, avoiding repeated I/O, resize, and distance-transform calls.

Usage:
    python scripts/data_adapt.py \
        --root /path/to/datasets \
        --out /path/to/adapted_data \
        --datasets masd_1 sbvpi syncroi_1 \
        --image-size 512 \
        --max-points 4

Output structure:
    <out>/
        masd_1/
            <uid>.pt
            ...
        sbvpi/
            ...
        syncroi_1/
            ...
        manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

import albumentations as A
import cv2
import numpy as np
import torch
from tqdm import tqdm

from data.datasets import _REGISTRY, _load_image, _load_mask
from data.preprocessing import (
    derive_box_from_mask,
    derive_negative_points_from_mask,
    derive_points_from_mask,
)


def _build_resize_pad(image_size: int) -> A.Compose:
    """Resize+paddonly (no augment, no normalise). Returns HWC float image."""
    return A.Compose([
        A.LongestMaxSize(max_size=image_size, interpolation=1),
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0, fill=0),
    ])


def _make_uid(dataset: str, img_path: str) -> str:
    stem = Path(img_path).stem
    return f"{dataset}_{stem}_{abs(hash(img_path)) % (10**8)}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pre-process datasets into .pt files for faster training."
    )
    p.add_argument("--root", required=True,
                    help="Root folder containing dataset subdirectories.")
    p.add_argument("--out", required=True,
                    help="Output folder for adapted data.")
    p.add_argument("--datasets", nargs="+", default=list(_REGISTRY.keys()),
                    choices=list(_REGISTRY.keys()),
                    help="Datasets to adapt (default: all).")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--max-points", type=int, default=4)
    return p.parse_args()


def _resolve_ds_root(base: Path, ds_name: str) -> Path:
    """Find the dataset directory under `base`, trying case variants + listing fallback."""
    candidates = [
        base / ds_name,
        base / ds_name.lower(),
        base / ds_name.upper(),
    ]
    for c in candidates:
        if c.is_dir():
            return c
    # Case-insensitive scan of the parent directory.
    target_lower = ds_name.lower()
    for child in base.iterdir():
        if child.is_dir() and child.name.lower() == target_lower:
            return child
    raise FileNotFoundError(
        f"Dataset directory for {ds_name!r} not found under {base}. "
        f"Tried: {[str(c) for c in candidates]}"
    )


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tf = _build_resize_pad(args.image_size)

    manifest: dict[str, list[dict[str, Any]]] = {}
    total = 0
    empty_skipped = 0
    adapt_times: list[float] = []

    for ds_name in args.datasets:
        cls = _REGISTRY[ds_name]
        ds_root = _resolve_ds_root(root, ds_name)
        ds = cls(root=str(ds_root), augment=False,
                  image_size=args.image_size)
        ds_out = out / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)
        manifest[ds_name] = []

        for img_path, mask_path in tqdm(ds.pairs, desc=f"Adapting {ds_name}"):
            t0 = time.time()

            img = _load_image(img_path)          # HWC uint8 RGB
            mask_arr = _load_mask(mask_path)      # HW uint8 {0,1}

            if img.shape[:2] != mask_arr.shape[:2]:
                mask_arr = cv2.resize(
                    mask_arr, (img.shape[1], img.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            out_tf = tf(image=img, mask=mask_arr)
            img_rp = out_tf["image"]               # HWC uint8
            mask_rp = out_tf["mask"]                # HW uint8 {0,1}

            # Derive box + points from the resized+padded mask.
            box = derive_box_from_mask(mask_rp)
            if box is None:
                empty_skipped += 1
                continue

            n_pos = args.max_points // 2
            pos_pts = derive_points_from_mask(mask_rp, max_points=n_pos)
            neg_pts = derive_negative_points_from_mask(mask_rp, n_neg=n_pos)

            all_pts = pos_pts + neg_pts
            all_labels = [1.0] * len(pos_pts) + [0.0] * len(neg_pts)

            pts_arr = np.full((args.max_points, 2), -1, dtype=np.float32)
            pt_labels = np.full((args.max_points,), -1, dtype=np.float32)
            for i, (x, y) in enumerate(all_pts):
                if i >= args.max_points:
                    break
                pts_arr[i] = [x, y]
                pt_labels[i] = all_labels[i]

            uid = _make_uid(ds_name, img_path)

            # Convert to float tensors (no normalise — training handles it).
            img_t = torch.from_numpy(img_rp.transpose(2, 0, 1).astype(np.float32) / 255.0)
            mask_t = torch.from_numpy(mask_rp.astype(np.float32)).unsqueeze(0)

            sample = {
                "image": img_t,                    # 3xHxW float [0,1]
                "mask": mask_t,                     # 1xHxW float {0,1}
                "box": torch.tensor(box, dtype=torch.float32),
                "points": torch.from_numpy(pts_arr),
                "point_labels": torch.from_numpy(pt_labels),
                "image_path": img_path,
                "dataset": ds_name,
                "uid": uid,
            }

            torch.save(sample, ds_out / f"{uid}.pt")

            adapt_times.append(time.time() - t0)
            manifest[ds_name].append({
                "uid": uid,
                "pt_path": str((ds_out / f"{uid}.pt").resolve()),
                "image_path": img_path,
                "mask_path": mask_path,
                "box": box,
                "n_points": len(pos_pts) + len(neg_pts),
            })
            total += 1

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    avg = np.mean(adapt_times) if adapt_times else 0
    print(
        f"Adapted {total} samples across {len(args.datasets)} datasets "
        f"({empty_skipped} empty masks skipped). "
        f"Avg {avg*1000:.1f}ms/sample. "
        f"Output: {out}"
    )


if __name__ == "__main__":
    main()
