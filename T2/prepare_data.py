"""One-time downsize of large source images.

Big SBVPI (3208×2236) and MASD (1139×420) JPEGs are expensive to decode +
resize on every training step. Pre-resize them once to a manageable size,
write to <SOURCE>_resized/{Images,Masks}, and let data_sources.py point
at those.

Usage:
    python prepare_data.py --source SBVPI --target 512
    python prepare_data.py --source MASD  --target 512

After running this for every large source, training per-epoch time should
drop by ~3-5× and RAM pressure should drop substantially.

Output layout:
    <DATA_ROOT>/<source>_resized/Images/<filename>
    <DATA_ROOT>/<source>_resized/Masks/<filename>
"""

from __future__ import annotations
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
from tqdm import tqdm

from data_sources import DATA_ROOT


_IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _resize_one(args):
    src, dst, target, is_mask = args
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        return f"FAIL: {src}"
    h, w = img.shape[:2]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if max(h, w) <= target:
        cv2.imwrite(str(dst), img)
        return None
    scale = target / max(h, w)
    new = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    out = cv2.resize(img, new, interpolation=interp)
    cv2.imwrite(str(dst), out)
    return None


def _list_files(root: Path):
    if not root.is_dir():
        return []
    return [p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in _IMG_EXTS]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True,
                   help="Source dir name under DATA_ROOT (e.g. SBVPI, MASD).")
    p.add_argument("--target", type=int, default=512,
                   help="Longest-edge target in pixels. 512 is plenty for 256² training.")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    src_root = Path(DATA_ROOT) / args.source
    dst_root = Path(DATA_ROOT) / f"{args.source}_resized"

    if not src_root.is_dir():
        print(f"ERROR: source dir does not exist: {src_root}")
        return

    jobs = []
    for sub, is_mask in [("Images", False), ("Masks", True)]:
        sd = src_root / sub
        dd = dst_root / sub
        for src in _list_files(sd):
            jobs.append((src, dd / src.name, args.target, is_mask))

    if not jobs:
        print(f"No image files found under {src_root}.")
        return

    print(f"Resizing {len(jobs)} files from {src_root} -> {dst_root}")
    print(f"  longest edge -> {args.target} px,  parallel workers: {args.workers}")
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in tqdm(pool.map(_resize_one, jobs), total=len(jobs)):
            if result:
                failures.append(result)

    if failures:
        print(f"\n{len(failures)} files failed. First 5:")
        for f in failures[:5]:
            print(f"  {f}")
    print(f"\nDone. data_sources.py is already configured to use "
          f"{args.source}_resized/.")


if __name__ == "__main__":
    main()
