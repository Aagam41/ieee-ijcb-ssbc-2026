"""Run inference and assemble an SSBC 2026 submission.

Letterbox-aware: each test image is letterboxed to a square (preserving
aspect ratio) before going to the model; the prediction is cropped back to
the un-letterboxed region, resized to the original image size, and finally
resized to the SSBC required 400×300.

Also accepts both the new (dict) and legacy (bare state_dict) checkpoint
formats produced by train.py.
"""

from __future__ import annotations
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CONFIG
from model import EnhancedU2Net
from dataset import TestDataset


SUBMISSION_W, SUBMISSION_H = 400, 300
DATASETS = ("a", "SMD+SLD", "b")


# ---------------------------------------------------------------------------
def _binarize(prob_uint8: np.ndarray, threshold) -> np.ndarray:
    """Binarize a 0-255 uint8 probability map.

    threshold can be:
      - 'otsu'            : Otsu's automatic threshold (per-image)
      - float in [0, 1]   : fraction of 255 used as fixed cutoff
      - int  in [0, 255]  : raw uint8 cutoff
    """
    if isinstance(threshold, str) and threshold.lower() == "otsu":
        _, mask = cv2.threshold(prob_uint8, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask.astype(np.uint8)

    t = float(threshold)
    cutoff = int(round(t * 255)) if t <= 1.0 else int(round(t))
    cutoff = max(0, min(255, cutoff))
    mask = (prob_uint8 > cutoff).astype(np.uint8) * 255
    return mask


def _autocast_ctx(cfg, device: torch.device):
    if not cfg.use_amp or device.type != "cuda":
        return nullcontext()
    dtype = {"bfloat16": torch.bfloat16,
             "float16":  torch.float16}[cfg.amp_dtype]
    return torch.autocast(device_type="cuda", dtype=dtype)


def _save_pair(args):
    pred_path, bin_path, prob_resized, threshold = args
    cv2.imwrite(str(pred_path), prob_resized)
    cv2.imwrite(str(bin_path), _binarize(prob_resized, threshold))


def _load_state_dict_for_inference(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        sd = ckpt["model"]
        meta = {k: v for k, v in ckpt.items() if k != "model"}
        if meta:
            print(f"  checkpoint metadata: {meta}")
    else:
        sd = ckpt
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    return sd


# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_dataset(model: torch.nn.Module, device: torch.device, cfg,
                    test_dir: Path, pred_dir: Path, bin_dir: Path,
                    expected: set | None,
                    batch_size: int, num_workers: int,
                    threshold) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)

    dataset = TestDataset(str(test_dir), image_size=cfg.image_size)
    if len(dataset) == 0:
        print(f"  (no images in {test_dir})")
        return

    pin = torch.cuda.is_available()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=pin,
                        persistent_workers=(num_workers > 0))

    written = set()
    autocast = lambda: _autocast_ctx(cfg, device)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for x, meta, names in tqdm(loader, desc=f"  {test_dir.name}"):
            x = x.to(device, non_blocking=True)
            if cfg.use_channels_last and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)

            with autocast():
                fuse, _ = model(x)
                probs = torch.sigmoid(fuse).float()

            probs_np = probs.cpu().numpy()              # (B, 1, S, S)
            jobs = []
            for i, name in enumerate(names):
                # meta = [orig_W, orig_H, pad_top, pad_left, new_w, new_h]
                w0, h0, pad_top, pad_left, new_w, new_h = [
                    int(v) for v in meta[i].tolist()
                ]
                # 1) crop the un-padded region from the model's prediction
                pmap = probs_np[i, 0,
                                pad_top:pad_top + new_h,
                                pad_left:pad_left + new_w]
                # 2) resize to original image dims
                prob_orig = cv2.resize(pmap, (w0, h0),
                                       interpolation=cv2.INTER_LINEAR)
                # 3) and then to SSBC submission size
                prob_uint8 = (prob_orig * 255).clip(0, 255).astype(np.uint8)
                prob_resized = cv2.resize(prob_uint8,
                                          (SUBMISSION_W, SUBMISSION_H),
                                          interpolation=cv2.INTER_LINEAR)

                stem = Path(name).stem
                out_name = stem + ".png"
                jobs.append((pred_dir / out_name, bin_dir / out_name,
                             prob_resized, threshold))
                written.add(out_name)
            list(pool.map(_save_pair, jobs))

    if expected is not None:
        missing = expected - written
        extra = written - expected
        if missing:
            print(f"  WARNING: {len(missing)} expected files not produced. "
                  f"First 5: {sorted(missing)[:5]}")
        if extra:
            print(f"  WARNING: {len(extra)} extra files. "
                  f"First 5: {sorted(extra)[:5]}")


# ---------------------------------------------------------------------------
def _parse_threshold(s: str):
    """Accept either 'otsu' or a numeric value (interpreted as a fraction
    in [0,1] when <=1, else as a raw 0-255 cutoff)."""
    if s is None:
        return 0.3
    if s.lower() == "otsu":
        return "otsu"
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--threshold must be 'otsu' or a number, got {s!r}")
    if v < 0 or v > 255:
        raise argparse.ArgumentTypeError(
            f"--threshold {v} out of range [0, 255]")
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--test_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--expected_files", default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--threshold", type=_parse_threshold, default=0.7,
                   help="Binarization threshold for the binary submission "
                        "masks. Pass a fraction in [0,1] (default 0.3), a "
                        "raw 0-255 cutoff, or the literal string 'otsu' for "
                        "per-image Otsu thresholding.")
    args = p.parse_args()

    cfg = CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if cfg.tf32:
            torch.set_float32_matmul_precision("high")

    model = EnhancedU2Net(in_ch=cfg.in_channels, out_ch=cfg.num_classes).to(device)
    if cfg.use_channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    sd = _load_state_dict_for_inference(args.ckpt, device)
    model.load_state_dict(sd)
    model.eval()

    if cfg.use_compile:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("torch.compile enabled (mode=reduce-overhead).")
        except Exception as e:
            print(f"torch.compile failed ({e}); running eager.")

    print(f"Loaded checkpoint: {args.ckpt}  (device: {device})")
    print(f"Binarization threshold: {args.threshold}")

    expected_per_dataset = {}
    if args.expected_files:
        with open(args.expected_files) as f:
            data = json.load(f)
        for ds in DATASETS:
            expected_per_dataset[ds] = set(data.get(ds, []))

    out_root = Path(args.out_dir)
    for ds in DATASETS:
        print(f"\n=== {ds} ===")
        test_dir = Path(args.test_root) / ds
        if not test_dir.is_dir():
            print(f"  SKIPPING: {test_dir} not found.")
            continue
        predict_dataset(
            model=model, device=device, cfg=cfg,
            test_dir=test_dir,
            pred_dir=out_root / ds / "Predictions",
            bin_dir=out_root / ds / "Binarised",
            expected=expected_per_dataset.get(ds),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            threshold=args.threshold,
        )

    print(f"\nDone. Submission written to: {out_root}")


if __name__ == "__main__":
    main()
