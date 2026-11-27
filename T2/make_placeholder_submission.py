"""Generate a *placeholder* SSBC 2026 submission directory.

This is **only** for validating that the directory structure and filenames
match what `check_submission.py` expects. The Binarised masks are all-zero
(strict 0/255), which satisfies the binary-format check. The Predictions
folders are left empty — `check_submission.py` accepts that with a warning.

DO NOT submit this directly. Replace with real predictions from `predict.py`.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

DATASETS = ("MOBIUS", "SMD+SLD", "SynMOBIUS")
W, H = 400, 300


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--expected_files", required=True,
                   help="Path to expected_files.json from the SSBC checker.")
    p.add_argument("--out_dir", required=True,
                   help="Where to write the placeholder submission.")
    args = p.parse_args()

    with open(args.expected_files) as f:
        expected = json.load(f)

    out_root = Path(args.out_dir)
    blank = (np.zeros((H, W), dtype=np.uint8))           # all-black, strictly binary

    for ds in DATASETS:
        ds_dir = out_root / ds
        pred_dir = ds_dir / "Predictions"
        bin_dir = ds_dir / "Binarised"
        pred_dir.mkdir(parents=True, exist_ok=True)
        bin_dir.mkdir(parents=True, exist_ok=True)

        names = expected.get(ds, [])
        print(f"{ds}: writing {len(names)} placeholder Binarised masks "
              f"(Predictions left empty).")
        for name in names:
            Image.fromarray(blank, mode="L").save(bin_dir / name, optimize=True)

    print(f"\nPlaceholder submission written to: {out_root}")
    print("Validate with:  python check_submission.py "
          f"{out_root} -e {args.expected_files}")


if __name__ == "__main__":
    main()
