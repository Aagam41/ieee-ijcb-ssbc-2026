# generate_submission.py
# Thin wrapper around predict.py that runs SSBC T2 inference and additionally
# generates manual-review overlay JPGs.
#
# Output layout:
#   <out_dir>/<ckpt_name>/
#   ├── MOBIUS/{Predictions,Binarised}/
#   ├── SMD+SLD/{Predictions,Binarised}/
#   ├── SynMOBIUS/{Predictions,Binarised}/
#   └── overlay/{MOBIUS,SMD+SLD,SynMOBIUS}/   (input + red mask, JPG)
#
# Inference (model load, letterbox, batched forward, prob+binary writes) is
# done by predict.predict_dataset. We only add the overlay step on top.
#
# Usage:
#   python generate_submission.py \
#       --ckpt checkpoints/sslss.pt \
#       --test_root "/path/to/T2 Test" \
#       --out_dir   ./submission

from __future__ import annotations
import argparse, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from config import CONFIG
from model import EnhancedU2Net

# Reuse everything from predict.py — no copy-paste.
from predict import (
    DATASETS,
    _load_state_dict_for_inference,
    predict_dataset,
)


# ---------------- CLI ----------------
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt",          required=True)
ap.add_argument("--test_root",     required=True,
                help="parent dir containing the dataset folders")
ap.add_argument("--out_dir",       default="./submission")
ap.add_argument("--batch_size",    type=int, default=32)
ap.add_argument("--num_workers",   type=int, default=8)
ap.add_argument("--threshold",     default="0.3",
                help="Binarization threshold: float in [0,1], int in [0,255], "
                     "or 'otsu'. Forwarded to predict.predict_dataset.")
ap.add_argument("--expected_files",default=None,
                help="optional path to expected_files.json for validation")
ap.add_argument("--overlay_alpha", type=float, default=0.45)
ap.add_argument("--skip_overlay",  action="store_true")
args = ap.parse_args()


# ---------------- threshold parsing (same rule as predict.py) ----------------
def _parse_threshold(s):
    if isinstance(s, (int, float)):  return float(s)
    if s.lower() == "otsu":          return "otsu"
    return float(s)
threshold = _parse_threshold(args.threshold)


# ---------------- model load (matches predict.py exactly) ----------------
cfg = CONFIG
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    if cfg.tf32:
        torch.set_float32_matmul_precision("high")

model = EnhancedU2Net(in_ch=cfg.in_channels, out_ch=cfg.num_classes).to(device)
if cfg.use_channels_last and device.type == "cuda":
    model = model.to(memory_format=torch.channels_last)
model.load_state_dict(_load_state_dict_for_inference(args.ckpt, device))
model.eval()
if cfg.use_compile:
    try:
        model = torch.compile(model, mode="reduce-overhead")
        print("torch.compile enabled (mode=reduce-overhead).")
    except Exception as e:
        print(f"torch.compile failed ({e}); running eager.")
print(f"Loaded checkpoint: {args.ckpt}  (device: {device})")
print(f"Threshold: {threshold}")


# ---------------- output dirs (rooted under <ckpt_name>) ----------------
ckpt_name = Path(args.ckpt).stem
root = Path(args.out_dir) / ckpt_name
print(f"Output root: {root.resolve()}")


# ---------------- expected_files (optional) ----------------
expected_per_dataset = {}
if args.expected_files:
    with open(args.expected_files) as f:
        data = json.load(f)
    for ds in DATASETS:
        expected_per_dataset[ds] = set(data.get(ds, []))


# ---------------- step 1: run predict.predict_dataset per dataset ----------------
for ds in DATASETS:
    print(f"\n=== {ds} ===")
    test_dir = Path(args.test_root) / ds
    if not test_dir.is_dir():
        print(f"  SKIPPING: {test_dir} not found.")
        continue
    predict_dataset(
        model=model, device=device, cfg=cfg,
        test_dir=test_dir,
        pred_dir=root / ds / "Predictions",
        bin_dir =root / ds / "Binarised",
        expected=expected_per_dataset.get(ds),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threshold=threshold,
    )


# ---------------- step 2: overlays (the only thing predict.py doesn't do) ----------------
def make_overlay(img_bgr_path: Path, bin_mask_path: Path,
                 out_path: Path, alpha: float):
    img = cv2.imread(str(img_bgr_path), cv2.IMREAD_COLOR)
    bin_mask = cv2.imread(str(bin_mask_path), cv2.IMREAD_GRAYSCALE)
    if img is None or bin_mask is None:
        return
    mask_resized = cv2.resize(bin_mask, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
    mask_bool = (mask_resized > 127)[..., None].astype(np.float32)
    red_bgr = np.array([0, 0, 255], dtype=np.float32)
    overlay = img.astype(np.float32) * (1 - alpha * mask_bool) \
            + red_bgr * (alpha * mask_bool)
    cv2.imwrite(str(out_path), overlay.clip(0, 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

if not args.skip_overlay:
    print("\n=== overlays ===")
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    pool = ThreadPoolExecutor(max_workers=args.num_workers)
    overlay_total = 0
    for ds in DATASETS:
        test_dir = Path(args.test_root) / ds
        bin_dir  = root / ds / "Binarised"
        ov_dir   = root / "overlay" / ds
        if not test_dir.is_dir() or not bin_dir.is_dir():
            continue
        ov_dir.mkdir(parents=True, exist_ok=True)

        # Pair test images with their generated binary masks by stem
        test_by_stem = {p.stem: p for p in test_dir.rglob("*")
                        if p.suffix.lower() in exts}
        bin_by_stem  = {p.stem: p for p in bin_dir.glob("*.png")}
        common = sorted(test_by_stem.keys() & bin_by_stem.keys())

        for stem in common:
            pool.submit(make_overlay,
                        test_by_stem[stem], bin_by_stem[stem],
                        ov_dir / f"{stem}.jpg", args.overlay_alpha)
        overlay_total += len(common)
        print(f"  {ds:<10s}: {len(common)} overlays queued")
    pool.shutdown(wait=True)
    print(f"  overlays written: {overlay_total}  ({root/'overlay'}/)")

print(f"\nSubmission root: {root.resolve()}")
