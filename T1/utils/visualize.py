"""Mask + prompt visualization utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def overlay_mask(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.4,
) -> np.ndarray:
    """Return BGR image with `mask` colorized and blended over `image_rgb`."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    overlay = bgr.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(bgr, 1.0 - alpha, overlay, alpha, 0)


def draw_prompts(
    image_bgr: np.ndarray,
    box: list[int] | None,
    points: list[tuple[int, int]] | None,
    box_color: tuple[int, int, int] = (0, 0, 255),
    point_color: tuple[int, int, int] = (255, 255, 0),
) -> np.ndarray:
    img = image_bgr.copy()
    if box:
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), box_color, 2)
    if points:
        for x, y in points:
            cv2.circle(img, (int(x), int(y)), 5, point_color, -1)
    return img


def save_grid(images: list[np.ndarray], out_path: str | Path, cols: int = 3) -> None:
    """Save a row-major grid of equal-sized images."""
    if not images:
        return
    H, W = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    grid = np.zeros((H * rows, W * cols, 3), dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = i // cols, i % cols
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H))
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        grid[r * H : (r + 1) * H, c * W : (c + 1) * W] = img
    cv2.imwrite(str(out_path), grid)
