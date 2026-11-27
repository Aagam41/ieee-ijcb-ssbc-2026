"""
Prompt derivation from binary sclera masks.

- Bounding boxes: tight box over all non-zero pixels, optional padding.
- Positive points: distance-transform peak of each connected component.
  This is robust to crescent-shaped sclera regions (the scleral component
  curves around the iris, so its centroid often falls outside the region).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label


def derive_box_from_mask(
    mask: np.ndarray, pad_frac: float = 0.05
) -> list[int] | None:
    """
    Tight axis-aligned bbox over the foreground (sclera) of a binary mask.

    Args:
        mask: HxW array, non-zero where the sclera is.
        pad_frac: padding as a fraction of the bbox width/height on each side.

    Returns:
        [x0, y0, x1, y1] in pixel coords, or None if the mask is empty.
    """
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w, h = x1 - x0, y1 - y0
    px = max(1, int(round(w * pad_frac)))
    py = max(1, int(round(h * pad_frac)))
    H, W = mask.shape[:2]
    return [
        max(0, x0 - px),
        max(0, y0 - py),
        min(W - 1, x1 + px),
        min(H - 1, y1 + py),
    ]


def derive_points_from_mask(
    mask: np.ndarray,
    min_area: int = 50,
    max_points: int = 4,
) -> list[tuple[int, int]]:
    """
    One positive point per connected component, placed at the
    distance-transform peak (= deepest interior point).

    For typical eye images the sclera splits into two components separated
    by the iris, so this returns 2 points. With the iris at an extreme
    position only one component exists -> 1 point. Tiny components below
    `min_area` pixels are dropped (noise / annotation jitter).

    Args:
        mask: HxW binary mask.
        min_area: ignore components smaller than this (in pixels).
        max_points: cap on the number of points returned.

    Returns:
        List of (x, y) integer pixel coordinates.
    """
    binary = (mask > 0).astype(np.uint8)
    labels, n_comp = label(binary)
    if n_comp == 0:
        return []
    components = []
    for i in range(1, n_comp + 1):
        comp = labels == i
        area = int(comp.sum())
        if area < min_area:
            continue
        components.append((area, comp))
    # Sort by area desc, keep largest ones.
    components.sort(key=lambda x: -x[0])
    components = components[:max_points]
    points: list[tuple[int, int]] = []
    for _, comp in components:
        dt = distance_transform_edt(comp)
        y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
        points.append((int(x), int(y)))
    return points


def derive_points_inside_box(
    mask_or_box: np.ndarray | list[int],
    image_shape: tuple[int, int] | None = None,
    n_points: int = 2,
    eye_side: str | None = None,
) -> list[tuple[int, int]]:
    """
    Inference-time fallback when no mask is available: place points
    inside a predicted bounding box. Used after YOLO has produced a
    box but we don't have a sclera mask yet.

    Strategy:
    - If eye_side='left' (left eye): sclera is on the LEFT → positive
      points near the left edge, negative (iris) on the right.
    - If eye_side='right' (right eye): sclera on the RIGHT → positive
      points near the right edge, negative (iris) on the left.
    - If eye_side=None: place points at 25% and 75% along the box width,
      straddling the iris (default for forward-facing / unknown eyes).
    """
    if isinstance(mask_or_box, np.ndarray):
        box = derive_box_from_mask(mask_or_box)
        if box is None:
            return []
    else:
        box = list(mask_or_box)
    x0, y0, x1, y1 = box
    w = x1 - x0
    cy = (y0 + y1) // 2

    if eye_side == "left":
        # Sclera on the LEFT → positive at 15% and 30%, negative at 70%
        xs = [int(x0 + w * 0.15), int(x0 + w * 0.30)]
    elif eye_side == "right":
        # Sclera on the RIGHT → positive at 70% and 85%, negative at 30%
        xs = [int(x0 + w * 0.70), int(x0 + w * 0.85)]
    elif n_points <= 2:
        # Default: straddle the iris
        xs = [int(x0 + w * 0.25), int(x0 + w * 0.75)]
    else:
        xs = [int(x0 + w * t) for t in np.linspace(0.2, 0.8, n_points)]

    return [(x, cy) for x in xs[:n_points]]


def detect_eye_side_from_filename(filename: str) -> str | None:
    """
    Detect eye side (L/R) from dataset filename conventions.

    SBVPI:  ``{subj}{L|R}_{gaze}_{seq}.jpg``  e.g. ``24L_u_1.jpg``
    MOBIUS: ``{subj}_{session}{L|R}{gaze}_{seq}.png`` e.g. ``10_1i_Ll_1.png``

    Returns ``'left'``, ``'right'``, or ``None`` if not detectable.
    """
    stem = Path(filename).stem
    # Match patterns like _L, _R at word boundaries
    for token in stem.replace("-", "_").split("_"):
        if token in ("L",):
            return "left"
        if token in ("R",):
            return "right"
    # Fallback: scan for L or R followed by underscore or lowercase letter
    # e.g. "24L_u" → left, "10R_s" → right, "10_1i_Ll" → left
    import re
    m = re.search(r'([LR])(?=[_a-z])', stem)
    if m:
        return "left" if m.group(1) == "L" else "right"
    return None


def derive_negative_points_from_mask(
    mask: np.ndarray,
    n_neg: int = 2,
    boundary_dist: int = 20,
) -> list[tuple[int, int]]:
    """
    Sample hard-negative points from background pixels near the sclera
    boundary. These are locations just outside the sclera where the model
    is most likely to confuse background with foreground.

    Strategy: dilate the mask by `boundary_dist` pixels; any background
    pixel inside the dilated region is a candidate negative. We sample
    `n_neg` evenly spaced candidates from this boundary ring.
    """
    binary = (mask > 0).astype(np.uint8)
    struct = np.ones((boundary_dist, boundary_dist), dtype=bool)
    dilated = binary_dilation(binary, structure=struct)
    boundary = dilated & (~binary.astype(bool))
    ys, xs = np.where(boundary)
    if len(xs) == 0:
        return []
    n = min(n_neg, len(xs))
    indices = np.linspace(0, len(xs) - 1, n, dtype=int)
    return [(int(xs[i]), int(ys[i])) for i in indices]
