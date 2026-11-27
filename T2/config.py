"""Central hyperparameter configuration for the semi-supervised sclera
segmentation pipeline. Values follow the paper (arXiv:2501.07750).

Tuned for: RTX 5090 (32 GB) + Threadripper 9960X (24c/48t) + 64 GB RAM.

These defaults assume you have run prepare_data.py to pre-resize the large
labeled sources (SBVPI, MASD) to a manageable resolution. Without that
preprocessing, RAM will saturate. See README.md §Preparation.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    # ---- I/O ----
    image_size: int = 256
    submission_size: Tuple[int, int] = (400, 300)
    in_channels: int = 3
    num_classes: int = 1

    # ---- optimisation ----
    lr: float = 2e-4
    weight_decay: float = 1e-5
    batch_labeled: int = 16            # 32 GB VRAM accommodates this comfortably
    batch_unlabeled: int = 8           # × k_aug=2 → flat batch 16
    epochs: int = 100
    num_workers: int = 6              # 12 per loader × 2 loaders = 24 procs (1 per core)
    prefetch_factor: int = 2
    persistent_workers: bool = False    # safe once SBVPI is pre-resized

    # ---- semi-supervised ----
    k_aug: int = 2
    lambda_u_slope: float = 0.02
    lambda_ss_slope: float = 0.002

    # ---- augmentation parameters ----
    clahe_clip_limits: Tuple[float, ...] = (1.0, 1.2, 1.5, 1.5, 1.5, 2.0)
    clahe_grid_sizes:  Tuple[int, ...]   = (2, 4, 8, 8, 8, 16)
    gamma_low: float = 0.8
    gamma_high: float = 1.2
    rot_degrees: float = 5.0
    translate_pixels: int = 20
    p_rot: float = 0.5
    p_trans: float = 0.5

    # ---- supervised loss weights ----
    lambda1: float = 1.0
    lambda2: float = 1.0

    # =======================================================================
    # PERFORMANCE KNOBS
    # =======================================================================
    use_amp: bool = True
    amp_dtype: str = "bfloat16"

    use_channels_last: bool = True

    use_compile: bool = True
    compile_mode: str = "max-autotune"  # ~15-25% faster than "default" once warm.
                                        # If first run OOMs in autotune, switch to "default".

    tf32: bool = True
    cudnn_benchmark: bool = True


CONFIG = Config()
