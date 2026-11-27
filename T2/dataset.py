"""Dataset classes for semi-supervised sclera segmentation.

Pairing rule: for each labeled source, an image Images/<stem>.<ext1> is paired
with the mask Masks/<stem>.<ext2> if a file with the same stem exists in
Masks/. Images without a same-stem mask spill into the unlabeled pool for the
SSL consistency arm.

This module also implements:
  * Aspect-preserving letterbox resize (so wide MASD images aren't squished).
  * Random horizontal flip on labeled training pairs.
  * Worker init that disables OpenCV's internal thread pool.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.multiprocessing as tmp
from torch.utils.data import Dataset, DataLoader

from augmentations import (random_domain_augmentation, to_tensor,
                           mask_to_tensor, apply_clahe)


try:
    tmp.set_sharing_strategy("file_system")
except RuntimeError:
    pass


_IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(root: Path) -> List[Path]:
    return sorted([p for p in Path(root).rglob("*") if p.suffix.lower() in _IMG_EXTS])


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"Could not read mask: {path}")
    return m


def _worker_init_fn(_worker_id: int) -> None:
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)


# ---------------------------------------------------------------------------
# Letterbox resize (aspect-preserving)
# ---------------------------------------------------------------------------
def letterbox(img: np.ndarray, target: int, fill: int = 0,
              interp: int = cv2.INTER_LINEAR
              ) -> Tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = target / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    pad_top = (target - new_h) // 2
    pad_bot = target - new_h - pad_top
    pad_left = (target - new_w) // 2
    pad_right = target - new_w - pad_left

    if img.ndim == 3:
        value = [fill, fill, fill]
    else:
        value = fill
    padded = cv2.copyMakeBorder(resized, pad_top, pad_bot, pad_left, pad_right,
                                cv2.BORDER_CONSTANT, value=value)
    return padded, scale, pad_top, pad_left


# ---------------------------------------------------------------------------
# Multi-source labeled dataset (stem-based pairing)
# ---------------------------------------------------------------------------
class MultiSourceLabeledDataset(Dataset):
    """Image+mask pairs where Images/<stem>.* and Masks/<stem>.* both exist.

    Each *source* is a dict like
        {"name": "SBVPI",
         "images": "data/SBVPI/Images",
         "masks":  "data/SBVPI/Masks"}

    For every image in Images/, if a file with the same stem exists in
    Masks/, that image is labeled. Otherwise it goes to `unlabeled_overflow()`
    so the SSL arm can use it.
    """

    def __init__(self, sources: Sequence[Dict], image_size: int,
                 cfg, augment: bool = True, verbose: bool = True):
        self.cfg = cfg
        self.image_size = image_size
        self.augment = augment
        self.pairs: List[Tuple[Path, Path, str]] = []
        self._overflow: List[Path] = []

        for src in sources:
            name = src.get("name", "?")
            images_dir = Path(src["images"])
            masks_dir = Path(src["masks"])

            if not images_dir.is_dir():
                if verbose:
                    print(f"  [{name}] SKIP — images dir missing: {images_dir}")
                continue

            imgs = _list_images(images_dir)
            if not masks_dir.is_dir():
                self._overflow.extend(imgs)
                if verbose:
                    print(f"  [{name}] no Masks dir — {len(imgs)} images "
                          f"treated as unlabeled")
                continue

            # stem -> mask path
            mask_index: Dict[str, Path] = {p.stem: p for p in _list_images(masks_dir)}

            paired = 0
            extras: List[Path] = []
            for ip in imgs:
                mp = mask_index.get(ip.stem)
                if mp is not None:
                    self.pairs.append((ip, mp, name))
                    paired += 1
                else:
                    extras.append(ip)

            self._overflow.extend(extras)

            # masks that have no matching image (sanity warning)
            image_stems = {ip.stem for ip in imgs}
            orphan_masks = [m for s, m in mask_index.items() if s not in image_stems]

            if verbose:
                msg = (f"  [{name}] {paired} labeled pairs, "
                       f"{len(extras)} unlabeled extras")
                if orphan_masks:
                    msg += f", {len(orphan_masks)} masks had no matching image"
                print(msg)

        if not self.pairs:
            raise RuntimeError(
                "No labeled pairs found across any source. Check that mask "
                "filenames (without extension) match image filenames."
            )
        if verbose:
            print(f"  TOTAL labeled: {len(self.pairs)} pairs, "
                  f"{len(self._overflow)} unlabeled-overflow images")

    def unlabeled_overflow(self) -> List[Path]:
        return list(self._overflow)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ip, mp, _ = self.pairs[idx]
        img = _read_rgb(ip)
        mask = _read_mask(mp)

        img,  _, _, _ = letterbox(img,  self.image_size, fill=0,
                                  interp=cv2.INTER_LINEAR)
        mask, _, _, _ = letterbox(mask, self.image_size, fill=0,
                                  interp=cv2.INTER_NEAREST)

        if self.augment:
            idx_c = np.random.randint(len(self.cfg.clahe_clip_limits))
            img = apply_clahe(img, self.cfg.clahe_clip_limits[idx_c],
                              self.cfg.clahe_grid_sizes[idx_c])
            if np.random.random() < 0.5:
                img = cv2.flip(img, 1)
                mask = cv2.flip(mask, 1)

        return to_tensor(img), mask_to_tensor(mask)


# ---------------------------------------------------------------------------
# Multi-source unlabeled dataset
# ---------------------------------------------------------------------------
class MultiSourceUnlabeledDataset(Dataset):
    def __init__(self, sources: Sequence[Dict], image_size: int, cfg,
                 extra_paths: Sequence[Path] = (), verbose: bool = True):
        self.cfg = cfg
        self.image_size = image_size
        self.paths: List[Path] = list(extra_paths)

        if extra_paths and verbose:
            print(f"  [+overflow] {len(extra_paths)} images from labeled "
                  f"sources without masks")

        for src in sources:
            name = src.get("name", "?")
            images_dir = Path(src["images"])
            if not images_dir.is_dir():
                if verbose:
                    print(f"  [{name}] SKIP — images dir missing: {images_dir}")
                continue
            local = _list_images(images_dir)
            self.paths.extend(local)
            if verbose:
                print(f"  [{name}] {len(local)} unlabeled images")

        if not self.paths:
            raise RuntimeError("No unlabeled images found anywhere.")
        if verbose:
            print(f"  TOTAL unlabeled: {len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = _read_rgb(self.paths[idx])
        img, _, _, _ = letterbox(img, self.image_size, fill=0,
                                 interp=cv2.INTER_LINEAR)
        copies = [to_tensor(random_domain_augmentation(img, self.cfg))
                  for _ in range(self.cfg.k_aug)]
        return torch.stack(copies, dim=0)


# ---------------------------------------------------------------------------
# Test dataset
# ---------------------------------------------------------------------------
class TestDataset(Dataset):
    def __init__(self, images_dir: str, image_size: int):
        self.image_size = image_size
        self.paths = _list_images(Path(images_dir))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = _read_rgb(path)
        h0, w0 = img.shape[:2]
        padded, scale, pad_top, pad_left = letterbox(
            img, self.image_size, fill=0, interp=cv2.INTER_LINEAR)
        new_w = max(1, int(round(w0 * scale)))
        new_h = max(1, int(round(h0 * scale)))
        meta = torch.tensor([w0, h0, pad_top, pad_left, new_w, new_h],
                            dtype=torch.long)
        return to_tensor(padded), meta, path.name


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_train_loaders(labeled_sources: Sequence[Dict],
                        unlabeled_sources: Sequence[Dict],
                        cfg) -> Tuple[DataLoader, DataLoader]:
    print("Loading labeled data:")
    labeled = MultiSourceLabeledDataset(labeled_sources, cfg.image_size, cfg)
    overflow = labeled.unlabeled_overflow()

    print("Loading unlabeled data:")
    unlabeled = MultiSourceUnlabeledDataset(
        unlabeled_sources, cfg.image_size, cfg, extra_paths=overflow)

    pin = torch.cuda.is_available()
    persistent = bool(cfg.persistent_workers and cfg.num_workers > 0)

    common = dict(
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=persistent,
        worker_init_fn=_worker_init_fn,
    )
    if cfg.num_workers > 0:
        common["prefetch_factor"] = cfg.prefetch_factor

    labeled_loader = DataLoader(
        labeled, batch_size=cfg.batch_labeled, shuffle=True, **common,
    )
    unlabeled_loader = DataLoader(
        unlabeled, batch_size=cfg.batch_unlabeled, shuffle=True, **common,
    )
    return labeled_loader, unlabeled_loader
