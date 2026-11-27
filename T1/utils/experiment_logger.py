"""
Comprehensive experiment logger capturing system details, run metadata,
and per-epoch metrics into CSV files for paper-ready analysis.

Produces:
  experiment_meta.csv   — one row per run (GPU, CPU, config, timestamps, git)
  metrics.csv           — per-epoch train/val losses + scores
  system.csv            — per-epoch CPU/RAM/GPU aggregates
  timing.csv            — per-epoch wall-clock breakdown
"""

from __future__ import annotations

import csv
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


META_FIELDS: list[str] = [
    "run_id",
    "experiment_name",
    "timestamp_start_iso",
    "timestamp_start_unix",
    "git_commit_hash",
    "git_branch",
    "git_dirty",
    "hostname",
    "platform",
    "python_version",
    "torch_version",
    "cuda_version",
    "cuda_available",
    "gpu_count",
    "gpu_name_0",
    "gpu_mem_total_gb_0",
    "gpu_name_1",
    "gpu_mem_total_gb_1",
    "cpu_cores_physical",
    "cpu_cores_logical",
    "cpu_model_name",
    "ram_total_gb",
    "config_yaml",
    "data_sources",
    "n_train_samples",
    "n_val_samples",
    "image_size",
    "batch_size",
    "max_epochs",
    "swin_variant",
    "text_encoder",
    "loss_weights",
    "optimizer",
    "learning_rate",
    "weight_decay",
    "scheduler",
    "mixed_precision",
    "grad_clip",
    "n_points",
    "timestamp_end_iso",
    "timestamp_end_unix",
    "total_runtime_sec",
    "best_val_iou",
    "best_val_epoch",
]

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


class CSVLogger:
    def __init__(self, path: str | Path, fieldnames: list[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        self._has_header = self.path.exists() and self.path.stat().st_size > 0

    def append(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
            if not self._has_header:
                w.writeheader()
                self._has_header = True
            full = {k: row.get(k, "") for k in self.fieldnames}
            w.writerow(full)


def _get_git_info() -> dict[str, str]:
    info = {"git_commit_hash": "", "git_branch": "", "git_dirty": ""}
    try:
        info["git_commit_hash"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        info["git_branch"] = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        info["git_dirty"] = "yes" if status else "no"
    except Exception:
        pass
    return info


def _get_cpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        import psutil
        info["cpu_cores_physical"] = psutil.cpu_count(logical=False)
        info["cpu_cores_logical"] = psutil.cpu_count(logical=True)
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
    except Exception:
        pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model_name"] = line.split(":")[1].strip()
                    break
    except Exception:
        pass
    return info


def _get_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": str(torch.cuda.is_available()),
        "gpu_count": 0,
    }
    if not torch.cuda.is_available():
        return info
    info["gpu_count"] = torch.cuda.device_count()
    info["torch_version"] = torch.__version__
    try:
        info["cuda_version"] = torch.version.cuda or ""
    except Exception:
        pass
    for i in range(min(info["gpu_count"], 4)):
        try:
            info[f"gpu_name_{i}"] = torch.cuda.get_device_name(i)
            info[f"gpu_mem_total_gb_{i}"] = round(
                torch.cuda.get_device_properties(i).total_memory / 1e9, 2
            )
        except Exception:
            pass
    return info


def collect_system_metadata(cfg: dict | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    meta["hostname"] = platform.node()
    meta["platform"] = platform.platform()
    meta["python_version"] = platform.python_version()
    meta.update(_get_git_info())
    meta.update(_get_cpu_info())
    meta.update(_get_gpu_info())

    if cfg:
        meta["config_yaml"] = str(cfg)
        meta["data_sources"] = str(cfg.get("data", {}).get("roots", {}))
        meta["image_size"] = cfg.get("data", {}).get("image_size", 512)
        meta["batch_size"] = cfg.get("data", {}).get("batch_size", 8)
        meta["max_epochs"] = cfg.get("train", {}).get("epochs", 200)
        meta["swin_variant"] = cfg.get("model", {}).get("swin_variant", "tiny")
        meta["text_encoder"] = cfg.get("model", {}).get("text_encoder", "biomedclip")
        meta["loss_weights"] = str({
            "dice": cfg.get("loss", {}).get("dice_weight", 1.0),
            "bce": cfg.get("loss", {}).get("bce_weight", 1.0),
            "boundary": cfg.get("loss", {}).get("boundary_weight", 0.5),
        })
        meta["optimizer"] = cfg.get("train", {}).get("optimizer", "adamw")
        meta["learning_rate"] = cfg.get("train", {}).get("lr", 1e-4)
        meta["weight_decay"] = cfg.get("train", {}).get("weight_decay", 1e-2)
        meta["scheduler"] = cfg.get("train", {}).get("scheduler", "cosine")
        meta["mixed_precision"] = str(cfg.get("train", {}).get("mixed_precision", True))
        meta["grad_clip"] = cfg.get("train", {}).get("grad_clip", 1.0)
        meta["n_points"] = cfg.get("prompts", {}).get("n_points", 4)

    return meta


def init_meta_logger(log_dir: str | Path, run_id: str, meta: dict[str, Any]) -> CSVLogger:
    meta_log = CSVLogger(Path(log_dir) / "experiment_meta.csv", META_FIELDS)
    row = {k: meta.get(k, "") for k in META_FIELDS}
    row["run_id"] = run_id
    row["timestamp_start_iso"] = datetime.now().isoformat(timespec="seconds")
    row["timestamp_start_unix"] = time.time()
    meta_log.append(row)
    return meta_log


def finalize_meta_logger(meta_log: CSVLogger, run_id: str, log_dir: str | Path) -> None:
    rows = []
    path = Path(log_dir) / "experiment_meta.csv"
    if path.exists():
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("run_id") == run_id:
                    row["timestamp_end_iso"] = datetime.now().isoformat(timespec="seconds")
                    row["timestamp_end_unix"] = str(time.time())
                    row["total_runtime_sec"] = str(
                        time.time() - float(row.get("timestamp_start_unix", time.time()))
                    )
                rows.append(row)
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=META_FIELDS)
            w.writeheader()
            w.writerows(rows)
