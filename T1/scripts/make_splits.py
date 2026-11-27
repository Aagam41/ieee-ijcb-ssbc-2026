"""
Create train/val split JSON files from raw or adapted data.

Val is used only for model selection and evaluation — NOT for weight updates.

Supports two modes:
  --mode raw     : scans raw dataset folders (MOBIUS, SBVPI, SYNCROI)
  --mode adapted : reads manifest from `data_adapt.py` output

Usage:
    # Raw mode
    python scripts/make_splits.py --mode raw --root /path/to/datasets \
        --out /path/to/splits --val-split 0.1

    # Adapted mode
    python scripts/make_splits.py --mode adapted \
        --adapted /path/to/adapted_data --out /path/to/splits --val-split 0.1

Output:
    <out>/train.json   — list of sample dicts
    <out>/val.json     — list of sample dicts
    <out>/split_info.json — split parameters
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.datasets import _REGISTRY


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create train/val splits.")
    p.add_argument("--mode", choices=["raw", "adapted"], default="adapted")
    p.add_argument("--root", help="Root of raw dataset folders (for --mode raw).")
    p.add_argument("--adapted", help="Path to adapted data folder (for --mode adapted).")
    p.add_argument("--out", default="splits", help="Output directory for JSON splits.")
    p.add_argument("--val-split", type=float, default=0.1, help="Fraction for val.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _build_index_raw(root: Path) -> list[dict[str, Any]]:
    all_samples: list[dict[str, Any]] = []
    for ds_name, cls in _REGISTRY.items():
        ds_root = root / ds_name
        if not ds_root.exists():
            continue
        ds = cls(root=str(ds_root), augment=False)
        for img_path, mask_path in ds.pairs:
            all_samples.append({
                "dataset": ds_name,
                "image_path": str(img_path),
                "mask_path": str(mask_path),
            })
    return all_samples


def _build_index_adapted(adapted: Path) -> list[dict[str, Any]]:
    manifest_path = adapted / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No manifest.json found in {adapted}. Run data_adapt.py first."
        )
    manifest = json.loads(manifest_path.read_text())
    all_samples: list[dict[str, Any]] = []
    for ds_name, entries in manifest.items():
        for entry in entries:
            entry["dataset"] = ds_name
            all_samples.append(entry)
    if all_samples and "pt_path" not in all_samples[0]:
        raise KeyError(
            "Manifest entries are missing 'pt_path'. "
            "This key is required for adapted mode. "
            "Re-run data_adapt.py to regenerate the manifest."
        )
    return all_samples


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    if args.mode == "raw":
        if not args.root:
            raise ValueError("--root required for --mode raw")
        all_samples = _build_index_raw(Path(args.root))
    else:
        if not args.adapted:
            raise ValueError("--adapted required for --mode adapted")
        all_samples = _build_index_adapted(Path(args.adapted))

    if not all_samples:
        raise RuntimeError("No samples found. Check data paths.")

    rng.shuffle(all_samples)
    n_val = max(1, int(len(all_samples) * args.val_split))
    val = all_samples[:n_val]
    train = all_samples[n_val:]

    (out / "train.json").write_text(json.dumps(train, indent=2))
    (out / "val.json").write_text(json.dumps(val, indent=2))

    info = {
        "mode": args.mode,
        "n_total": len(all_samples),
        "n_train": len(train),
        "n_val": len(val),
        "val_split": args.val_split,
        "seed": args.seed,
    }
    (out / "split_info.json").write_text(json.dumps(info, indent=2))

    print(
        f"Split: {len(train)} train / {len(val)} val "
        f"(total {len(all_samples)}). "
        f"Output: {out}"
    )


if __name__ == "__main__":
    main()
