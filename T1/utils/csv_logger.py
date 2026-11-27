"""
Append-only CSV logger.

- Fixed schema (declared at construction) so column order is stable across
  resumes and inner-joins later are clean.
- Writes header automatically on first write.
- Survives resume: if the file already exists with a header, new rows
  append to it.
- Extra keys in the row are dropped; missing keys become empty strings.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


class CSVLogger:
    def __init__(self, path: str | Path, fieldnames: Iterable[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self._has_header = self.path.exists() and self.path.stat().st_size > 0

    def append(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=self.fieldnames, extrasaction="ignore"
            )
            if not self._has_header:
                w.writeheader()
                self._has_header = True
            full = {k: row.get(k, "") for k in self.fieldnames}
            w.writerow(full)


# ---------------------- standard schemas ------------------------------
METRICS_FIELDS: list[str] = [
    "run_id", "epoch",
    "train_total_loss", "train_dice_loss", "train_bce_loss", "train_boundary_loss",
    "val_total_loss", "val_dice_loss", "val_bce_loss", "val_boundary_loss",
    "val_iou", "val_dice_score", "val_precision", "val_recall", "val_f1",
    "val_pixel_acc",
    "lr", "p_gt_box",
]

SYSTEM_FIELDS: list[str] = [
    "run_id", "epoch", "n_samples",
    "cpu_percent_mean", "cpu_percent_max", "cpu_percent_min",
    "ram_used_gb_mean", "ram_used_gb_max", "ram_used_gb_min",
    "ram_percent_mean", "ram_percent_max", "ram_percent_min",
    "gpu_util_mean", "gpu_util_max", "gpu_util_min",
    "gpu_mem_used_gb_mean", "gpu_mem_used_gb_max", "gpu_mem_used_gb_min",
    "gpu_mem_total_gb_mean", "gpu_mem_total_gb_max",
    "gpu_mem_percent_mean", "gpu_mem_percent_max",
    "gpu_temp_c_mean", "gpu_temp_c_max",
    "gpu_power_w_mean", "gpu_power_w_max",
]

TIMING_FIELDS: list[str] = [
    "run_id", "epoch",
    "epoch_start_iso", "epoch_end_iso",
    "epoch_start_unix", "epoch_end_unix",
    "total_sec", "train_sec", "val_sec", "save_sec",
    "n_train_steps", "n_val_steps", "mean_step_sec",
]
