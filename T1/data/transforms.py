"""
Augmentation transforms for sclera segmentation.

Uses Albumentations to keep image+mask geometrically aligned. Boxes
and points are derived *after* the transform (in `datasets.py`), so we
don't need to track them through the augmentation pipeline.

Augmentations are chosen to be eye-safe — no large rotations that put
the eye outside the frame, no destructive blurs, modest color jitter
because sclera segmentation is sensitive to vessel color.
"""

from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transforms(image_size: int = 512, augment: bool = True) -> A.Compose:
    if augment:
        return A.Compose(
            [
                A.LongestMaxSize(max_size=image_size, interpolation=1),
                A.PadIfNeeded(
                    min_height=image_size,
                    min_width=image_size,
                    border_mode=0,
                    fill=0,
                ),
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    rotate=(-10, 10),
                    translate_percent=(-0.05, 0.05),
                    scale=(0.9, 1.1),
                    p=0.5,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.15, contrast_limit=0.15, p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.3
                ),
                A.GaussNoise(p=0.2),
                A.MotionBlur(blur_limit=3, p=0.1),
                A.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size, interpolation=1),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=0,
                fill=0,
            ),
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            ToTensorV2(),
        ]
    )
