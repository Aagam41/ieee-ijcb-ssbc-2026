"""
Dataset classes for SSBC 2026 Task 1.

Expected layout (all three datasets share the same top-level structure):

    <root>/
        MASD_1/
            Images/<img>.jpg
            Masks/<img>.png              (same stem)
        SBVPI/
            Images/<img>.jpg
            Masks/<img>_sclera.png        (stem + _sclera)
        SynCROI_1/
            Images/<img>.png
            Masks/<img>.png              (same stem)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import (
    derive_box_from_mask,
    derive_negative_points_from_mask,
    derive_points_from_mask,
)
from .transforms import build_transforms


@dataclass
class Sample:
    image: torch.Tensor          # 3xHxW float in [0,1]
    mask: torch.Tensor           # 1xHxW float in {0,1}
    box: torch.Tensor            # (4,) [x0,y0,x1,y1] in image coords
    points: torch.Tensor         # (N,2) (x,y), padded with -1 if N<max_points
    point_labels: torch.Tensor   # (N,) 1 = positive, -1 = padding
    text: str
    image_path: str


def _load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _load_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return (m > 127).astype(np.uint8)


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_MASK_EXTS = {".png"}


class _BaseScleraDataset(Dataset):
    name: str = "base"

    def __init__(
        self,
        root: str,
        image_size: int = 512,
        text_template: str = (
            "sclera region of the human eye, the white area surrounding the iris"
        ),
        augment: bool = True,
        max_points: int = 4,
        pairs: list[tuple[str, str]] | None = None,
    ) -> None:
        self.root = Path(root)
        self.image_size = image_size
        self.text_template = text_template
        self.max_points = max_points
        self.pairs: list[tuple[str, str]] = (
            pairs if pairs is not None else self._index()
        )
        if not self.pairs:
            raise RuntimeError(
                f"No image/mask pairs found for {self.name} under {self.root}. "
                "Verify dataset layout."
            )
        self.transforms = build_transforms(image_size=image_size, augment=augment)

    def _index(self) -> list[tuple[str, str]]:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Sample:
        img_path, mask_path = self.pairs[idx]
        img = _load_image(img_path)
        mask = _load_mask(mask_path)
        if img.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(
                mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        out = self.transforms(image=img, mask=mask)
        img_t = out["image"]
        mask_t = out["mask"].float()
        if mask_t.ndim == 2:
            mask_t = mask_t.unsqueeze(0)

        mask_np = mask_t.squeeze(0).cpu().numpy().astype(np.uint8)
        box = derive_box_from_mask(mask_np)
        if box is None:
            H, W = mask_np.shape
            box = [0, 0, W - 1, H - 1]

        n_pos = self.max_points // 2
        pos_pts = derive_points_from_mask(mask_np, max_points=n_pos)
        neg_pts = derive_negative_points_from_mask(mask_np, n_neg=n_pos)

        all_pts = pos_pts + neg_pts
        all_labels = [1.0] * len(pos_pts) + [0.0] * len(neg_pts)

        pts_arr = np.full((self.max_points, 2), -1, dtype=np.float32)
        labels = np.full((self.max_points,), -1, dtype=np.float32)
        for i, (x, y) in enumerate(all_pts):
            if i >= self.max_points:
                break
            pts_arr[i] = [x, y]
            labels[i] = all_labels[i]

        return Sample(
            image=img_t,
            mask=mask_t,
            box=torch.tensor(box, dtype=torch.float32),
            points=torch.from_numpy(pts_arr),
            point_labels=torch.from_numpy(labels),
            text=self.text_template,
            image_path=str(img_path),
        )


# ---- helpers reused by the concrete classes --------------------------------

def _img_mask_dir(root: Path) -> tuple[Path, Path]:
    """Return (img_dir, mask_dir) trying capitalised then lower-case names."""
    for candidate in [("Images", "Masks"), ("images", "masks")]:
        img_dir = root / candidate[0]
        mask_dir = root / candidate[1]
        if img_dir.is_dir() and mask_dir.is_dir():
            return img_dir, mask_dir
    raise FileNotFoundError(
        f"Neither Images/ + Masks/ nor images/ + masks/ found under {root}"
    )


def _same_stem_pairs(
    img_dir: Path, mask_dir: Path, img_exts: set[str], mask_exts: set[str]
) -> list[tuple[str, str]]:
    """Pair files in img_dir <-> mask_dir by matching stem and extension."""
    pairs: list[tuple[str, str]] = []
    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() not in img_exts:
            continue
        for mext in mask_exts:
            cand = mask_dir / f"{img_path.stem}{mext}"
            if cand.exists():
                pairs.append((str(img_path), str(cand)))
                break
    return pairs


# ---------------- MASD_1 ----------------------------------------------------
class MASD1Dataset(_BaseScleraDataset):
    name = "masd_1"

    def _index(self) -> list[tuple[str, str]]:
        img_dir, mask_dir = _img_mask_dir(self.root)
        return _same_stem_pairs(img_dir, mask_dir, _IMAGE_EXTS, _MASK_EXTS)


# ---------------- SBVPI -----------------------------------------------------
class SBVPIDataset(_BaseScleraDataset):
    name = "sbvpi"

    def _index(self) -> list[tuple[str, str]]:
        img_dir, mask_dir = _img_mask_dir(self.root)
        # SBVPI masks are named <img_stem>_sclera.png
        pairs: list[tuple[str, str]] = []
        for img_path in img_dir.iterdir():
            if img_path.suffix.lower() not in _IMAGE_EXTS:
                continue
            stem = img_path.stem
            if stem.endswith(("_sclera", "_iris", "_pupil", "_periocular")):
                continue
            mask_path = mask_dir / f"{stem}_sclera.png"
            if mask_path.exists():
                pairs.append((str(img_path), str(mask_path)))
        return pairs


# ---------------- SynCROI_1 ---------------------------------------------------
class SYNCROI1Dataset(_BaseScleraDataset):
    name = "syncroi_1"

    def _index(self) -> list[tuple[str, str]]:
        img_dir, mask_dir = _img_mask_dir(self.root)
        return _same_stem_pairs(img_dir, mask_dir, _IMAGE_EXTS, _MASK_EXTS)


# ---------------- factory + multi-dataset ----------------------------------
_REGISTRY: dict[str, type[_BaseScleraDataset]] = {
    "masd_1": MASD1Dataset,
    "sbvpi": SBVPIDataset,
    "syncroi_1": SYNCROI1Dataset,
}


def build_dataset(name: str, root: str, **kwargs: Any) -> _BaseScleraDataset:
    name = name.lower()
    if name not in _REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Available: {list(_REGISTRY)}")
    return _REGISTRY[name](root=root, **kwargs)


class ConcatScleraDataset(Dataset):
    def __init__(self, datasets: list[_BaseScleraDataset]) -> None:
        if not datasets:
            raise ValueError("ConcatScleraDataset requires >= 1 dataset")
        self.datasets = datasets
        self._lengths = [len(d) for d in datasets]
        self._cumulative = np.cumsum(self._lengths).tolist()

    def __len__(self) -> int:
        return self._cumulative[-1]

    def __getitem__(self, idx: int) -> Sample:
        for i, end in enumerate(self._cumulative):
            if idx < end:
                local = idx - (self._cumulative[i - 1] if i > 0 else 0)
                return self.datasets[i][local]
        raise IndexError(idx)


def split_indices(
    n: int, val_split: float, test_split: float, seed: int
) -> tuple[list[int], list[int], list[int]]:
    rng = random.Random(seed)
    idxs = list(range(n))
    rng.shuffle(idxs)
    n_val = int(round(n * val_split))
    n_test = int(round(n * test_split))
    val = idxs[:n_val]
    test = idxs[n_val : n_val + n_test]
    train = idxs[n_val + n_test :]
    return train, val, test


def collate_samples(batch: list[Sample]) -> dict[str, Any]:
    return {
        "image": torch.stack([s.image for s in batch]),
        "mask": torch.stack([s.mask for s in batch]),
        "box": torch.stack([s.box for s in batch]),
        "points": torch.stack([s.points for s in batch]),
        "point_labels": torch.stack([s.point_labels for s in batch]),
        "text": [s.text for s in batch],
        "image_path": [s.image_path for s in batch],
    }
