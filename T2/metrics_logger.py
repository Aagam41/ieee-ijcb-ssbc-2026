"""Per-step / per-epoch / per-run CSV metrics logging.

Three CSV files are written under `<log_root>/<run_id>/`:

  * steps.csv  — one row per training step
  * epochs.csv — one row per epoch (system metrics + averages)
  * run.csv    — one row written when the run starts (constants), then
                 overwritten at the end with final summary fields

All three include `run_id` and `stage`, so multiple runs can be concatenated
and joined in any database / pandas workflow.

System metrics are sampled by a background thread. GPU metrics use NVML if
available (preferred — gives true SM/memory utilisation %); falls back to
torch.cuda.* for memory only.
"""

from __future__ import annotations
import csv
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Optional dependencies — the logger degrades gracefully if missing.
# ---------------------------------------------------------------------------
try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

try:
    import pynvml  # NVIDIA Management Library — most accurate
    pynvml.nvmlInit()
    _HAS_NVML = True
except Exception:
    _HAS_NVML = False

import torch


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Background system-metrics sampler
# ---------------------------------------------------------------------------
class SystemSampler:
    """Samples GPU/CPU/RAM/disk metrics in a background thread.

    Call `start()` at the beginning of an epoch, `stop_and_summarize()` at
    the end. Returns a dict of summary stats over the epoch window.
    """

    def __init__(self, interval_seconds: float = 1.0):
        self.interval = interval_seconds
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._samples: List[Dict] = []
        self._proc = psutil.Process(os.getpid()) if _HAS_PSUTIL else None
        self._io_start = self._read_io_counters()

    def _read_io_counters(self):
        if self._proc is None:
            return None
        try:
            return self._proc.io_counters()
        except Exception:
            return None

    def _sample(self) -> Dict:
        s: Dict[str, float] = {}

        # ---- GPU ----
        if _HAS_NVML:
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                s["gpu_util_pct"] = float(util.gpu)
                s["gpu_mem_util_pct"] = float(util.memory)
                s["gpu_mem_used_gb"] = mem.used / 1024**3
                try:
                    s["gpu_temp_c"] = float(pynvml.nvmlDeviceGetTemperature(
                        h, pynvml.NVML_TEMPERATURE_GPU))
                except Exception:
                    pass
                try:
                    s["gpu_power_w"] = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                except Exception:
                    pass
            except Exception:
                pass
        elif torch.cuda.is_available():
            # Memory-only fallback
            s["gpu_mem_used_gb"] = torch.cuda.memory_allocated() / 1024**3
            s["gpu_mem_reserved_gb"] = torch.cuda.memory_reserved() / 1024**3

        # Always grab torch's view of memory (peak tracking lives there)
        if torch.cuda.is_available():
            s["torch_mem_allocated_gb"] = torch.cuda.memory_allocated() / 1024**3
            s["torch_mem_reserved_gb"] = torch.cuda.memory_reserved() / 1024**3

        # ---- CPU + RAM ----
        if _HAS_PSUTIL:
            s["cpu_util_pct"] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            s["ram_used_gb"] = (vm.total - vm.available) / 1024**3
            s["ram_available_gb"] = vm.available / 1024**3

        return s

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._samples.append(self._sample())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._stop.clear()
        self._samples = []
        self._io_start = self._read_io_counters()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop_and_summarize(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval)

        if not self._samples:
            return {}

        def _mean(key):
            vals = [s[key] for s in self._samples if key in s]
            return sum(vals) / len(vals) if vals else None

        def _max(key):
            vals = [s[key] for s in self._samples if key in s]
            return max(vals) if vals else None

        def _min(key):
            vals = [s[key] for s in self._samples if key in s]
            return min(vals) if vals else None

        out: Dict[str, float] = {
            "gpu_util_mean_pct": _mean("gpu_util_pct"),
            "gpu_mem_util_mean_pct": _mean("gpu_mem_util_pct"),
            "gpu_temp_mean_c": _mean("gpu_temp_c"),
            "gpu_power_mean_w": _mean("gpu_power_w"),
            "gpu_mem_used_gb_max": _max("gpu_mem_used_gb"),
            "torch_mem_allocated_gb_max": _max("torch_mem_allocated_gb"),
            "torch_mem_reserved_gb_max": _max("torch_mem_reserved_gb"),
            "cpu_util_mean_pct": _mean("cpu_util_pct"),
            "ram_used_gb_max": _max("ram_used_gb"),
            "ram_available_gb_min": _min("ram_available_gb"),
        }

        # Torch's authoritative peak memory (more reliable than the sampled max)
        if torch.cuda.is_available():
            out["torch_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            out["torch_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
            out["gpu_mem_reserved_gb_max"] = out["torch_peak_reserved_gb"]

        # Disk I/O delta over the epoch
        io_end = self._read_io_counters()
        if self._io_start is not None and io_end is not None:
            out["disk_read_mb_total"] = (io_end.read_bytes - self._io_start.read_bytes) / 1024**2
            out["disk_write_mb_total"] = (io_end.write_bytes - self._io_start.write_bytes) / 1024**2

        # Drop None values so CSV writer renders them as empty cells
        return {k: v for k, v in out.items() if v is not None}


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------
class _CSVWriter:
    """Append-only CSV writer that auto-creates header from first row's keys.

    If the file already exists, it is appended to and the header is taken
    from the existing first line (so resumed runs continue cleanly).
    """

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fields: Optional[List[str]] = None
        self._file = None
        self._writer = None
        if path.exists() and path.stat().st_size > 0:
            with open(path, "r", newline="") as f:
                first = f.readline().strip()
                if first:
                    self._fields = first.split(",")

    def write(self, row: Dict) -> None:
        if self._writer is None:
            if self._fields is None:
                self._fields = list(row.keys())
                mode = "w"
            else:
                # Add any new keys at the end (won't break existing rows)
                for k in row.keys():
                    if k not in self._fields:
                        self._fields.append(k)
                mode = "a"
            self._file = open(self.path, mode, newline="", buffering=1)
            self._writer = csv.DictWriter(self._file, fieldnames=self._fields,
                                          extrasaction="ignore")
            if mode == "w":
                self._writer.writeheader()
        # Pad row with missing fields
        full = {k: row.get(k, "") for k in self._fields}
        self._writer.writerow(full)
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()


# ---------------------------------------------------------------------------
# RunLogger — the public interface used by train.py
# ---------------------------------------------------------------------------
@dataclass
class RunLogger:
    log_root: str = "logs"
    stage: str = ""
    run_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d-%H%M%S"))

    sampler_interval_s: float = 1.0

    # Set after init
    run_dir: Path = field(init=False)
    steps_csv: _CSVWriter = field(init=False)
    epochs_csv: _CSVWriter = field(init=False)
    run_csv: _CSVWriter = field(init=False)

    _start_t: float = field(default=0.0, init=False)
    _start_iso: str = field(default="", init=False)
    _global_step: int = field(default=0, init=False)
    _sampler: Optional[SystemSampler] = field(default=None, init=False)
    _epoch_start_t: float = field(default=0.0, init=False)
    _epoch_start_iso: str = field(default="", init=False)
    _step_loss_buf: List[Dict] = field(default_factory=list, init=False)

    def __post_init__(self):
        self.run_dir = Path(self.log_root) / f"{self.stage}_{self.run_id}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.steps_csv = _CSVWriter(self.run_dir / "steps.csv")
        self.epochs_csv = _CSVWriter(self.run_dir / "epochs.csv")
        self.run_csv = _CSVWriter(self.run_dir / "run.csv")
        self._start_t = time.monotonic()
        self._start_iso = _now_iso()

    # ---- Run-level ------------------------------------------------------
    def write_run_header(self, cfg, n_labeled: int, n_unlabeled: int,
                         epochs_target: int) -> None:
        """Write the constants/system-info row for this run."""
        info: Dict = {
            "run_id": self.run_id,
            "stage": self.stage,
            "start_iso": self._start_iso,
            "end_iso": "",
            "total_seconds": "",
            # Hardware/software
            "gpu_name": "",
            "gpu_total_mem_gb": "",
            "cuda_version": getattr(torch.version, "cuda", "") or "",
            "torch_version": torch.__version__,
            "cudnn_version": str(torch.backends.cudnn.version() or ""),
            "cpu_model": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count() or 0,
            "ram_total_gb": "",
            "os": f"{platform.system()} {platform.release()}",
            "hostname": socket.gethostname(),
            # Hyperparameters
            "image_size": cfg.image_size,
            "batch_labeled": cfg.batch_labeled,
            "batch_unlabeled": cfg.batch_unlabeled,
            "k_aug": cfg.k_aug,
            "num_workers": cfg.num_workers,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "epochs_target": epochs_target,
            "epochs_completed": 0,
            "use_amp": cfg.use_amp,
            "amp_dtype": cfg.amp_dtype,
            "use_channels_last": cfg.use_channels_last,
            "use_compile": cfg.use_compile,
            "compile_mode": cfg.compile_mode,
            # Data
            "n_labeled_pairs": n_labeled,
            "n_unlabeled_images": n_unlabeled,
            # Final placeholders
            "final_mean_loss_total": "",
            "final_mean_loss_sup": "",
        }
        if torch.cuda.is_available():
            try:
                info["gpu_name"] = torch.cuda.get_device_name(0)
                info["gpu_total_mem_gb"] = (
                    torch.cuda.get_device_properties(0).total_memory / 1024**3)
            except Exception:
                pass
        if _HAS_PSUTIL:
            info["ram_total_gb"] = psutil.virtual_memory().total / 1024**3

        self._run_row = info
        self.run_csv.write(info)

    def finalize_run(self, epochs_completed: int, final_means: Dict) -> None:
        end_iso = _now_iso()
        total_seconds = time.monotonic() - self._start_t
        # Re-write the run.csv with the final fields filled in.
        self._run_row.update({
            "end_iso": end_iso,
            "total_seconds": round(total_seconds, 2),
            "epochs_completed": epochs_completed,
            "final_mean_loss_total": final_means.get("mean_loss_total", ""),
            "final_mean_loss_sup": final_means.get("mean_loss_sup", ""),
        })
        # Overwrite (single-row file)
        with open(self.run_dir / "run.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self._run_row.keys()),
                               extrasaction="ignore")
            w.writeheader()
            w.writerow(self._run_row)

    # ---- Epoch-level ----------------------------------------------------
    def epoch_begin(self, epoch: int) -> None:
        self._epoch_start_t = time.monotonic()
        self._epoch_start_iso = _now_iso()
        self._step_loss_buf = []
        self._sampler = SystemSampler(interval_seconds=self.sampler_interval_s)
        self._sampler.start()

    def epoch_end(self, epoch: int, lambdas: Dict) -> Dict:
        epoch_seconds = time.monotonic() - self._epoch_start_t
        sampler_summary = self._sampler.stop_and_summarize() if self._sampler else {}
        self._sampler = None

        # Average each numeric field in step buffer
        means: Dict[str, float] = {}
        if self._step_loss_buf:
            keys = self._step_loss_buf[0].keys()
            for k in keys:
                if k in ("loss_total", "loss_sup", "loss_u", "loss_ss",
                         "loss_sup_ce", "loss_sup_dice", "loss_sup_boundary",
                         "loss_sup_surface", "step_seconds"):
                    vals = [r[k] for r in self._step_loss_buf if r[k] is not None]
                    if vals:
                        means["mean_" + k] = sum(vals) / len(vals)
            n_steps = len(self._step_loss_buf)
            samples_per_sec = (n_steps / epoch_seconds) if epoch_seconds > 0 else 0
        else:
            n_steps = 0
            samples_per_sec = 0

        row: Dict = {
            "run_id": self.run_id,
            "stage": self.stage,
            "epoch": epoch,
            "start_iso": self._epoch_start_iso,
            "end_iso": _now_iso(),
            "epoch_seconds": round(epoch_seconds, 3),
            "n_steps": n_steps,
            "samples_per_second": round(samples_per_sec, 3),
            "lambda_u": lambdas.get("lambda_u"),
            "lambda_ss": lambdas.get("lambda_ss"),
            "lambda3_dice": lambdas.get("lambda3_dice"),
            "lambda4_surface": lambdas.get("lambda4_surface"),
        }
        row.update(means)
        row.update(sampler_summary)
        self.epochs_csv.write(row)
        return row

    # ---- Step-level -----------------------------------------------------
    def log_step(self, epoch: int, step_in_epoch: int,
                 losses: Dict, lambdas: Dict, lr: float,
                 step_seconds: float) -> None:
        self._global_step += 1
        row = {
            "run_id": self.run_id,
            "stage": self.stage,
            "epoch": epoch,
            "global_step": self._global_step,
            "step_in_epoch": step_in_epoch,
            "timestamp_iso": _now_iso(),
            "wall_seconds_from_start": round(time.monotonic() - self._start_t, 3),
            "loss_total": losses.get("total"),
            "loss_sup": losses.get("sup"),
            "loss_u": losses.get("u"),
            "loss_ss": losses.get("ss"),
            "loss_sup_ce": losses.get("sup_ce"),
            "loss_sup_dice": losses.get("sup_dice"),
            "loss_sup_boundary": losses.get("sup_boundary"),
            "loss_sup_surface": losses.get("sup_surface"),
            "lambda_u": lambdas.get("lambda_u"),
            "lambda_ss": lambdas.get("lambda_ss"),
            "lambda3_dice": lambdas.get("lambda3_dice"),
            "lambda4_surface": lambdas.get("lambda4_surface"),
            "lr": lr,
            "step_seconds": round(step_seconds, 4),
        }
        self.steps_csv.write(row)
        self._step_loss_buf.append(row)

    def close(self):
        self.steps_csv.close()
        self.epochs_csv.close()
        self.run_csv.close()
