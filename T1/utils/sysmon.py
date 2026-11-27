"""
System resource monitor.

Spawns a daemon thread that samples CPU/RAM (psutil) and GPU
(pynvml/NVML) stats every `interval` seconds while training. On
`stop()` it returns aggregated mean/max/min for each metric.

Designed to be wrapped around a single epoch:

    sysmon = SystemMonitor(interval=5.0)
    sysmon.start()
    ... train one epoch ...
    stats = sysmon.stop()  # dict with *_mean/*_max/*_min keys

If no GPU or NVML is unavailable, GPU fields are simply absent from
the result — the caller writes them as empty strings into the CSV.
"""

from __future__ import annotations

import threading
import time
from typing import Any

try:
    import psutil  # type: ignore
    _PSUTIL_OK = True
except ImportError:
    _PSUTIL_OK = False

try:
    import pynvml  # type: ignore
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    _NVML_OK = False


class SystemMonitor:
    def __init__(self, interval: float = 5.0, gpu_index: int = 0) -> None:
        self.interval = max(0.5, float(interval))
        self.gpu_index = gpu_index
        self._handle: Any = None
        if _NVML_OK:
            try:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            except Exception:
                self._handle = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._samples: list[dict] = []

    # -------- one sample ------------------------------------------------
    def _sample(self) -> None:
        rec: dict[str, float] = {"ts": time.time()}
        if _PSUTIL_OK:
            rec["cpu_percent"] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            rec["ram_used_gb"] = vm.used / 1e9
            rec["ram_percent"] = vm.percent
        if self._handle is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._handle, pynvml.NVML_TEMPERATURE_GPU
                )
                try:
                    power = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                except Exception:
                    power = float("nan")
                rec.update(
                    {
                        "gpu_util": float(util.gpu),
                        "gpu_mem_used_gb": mem.used / 1e9,
                        "gpu_mem_total_gb": mem.total / 1e9,
                        "gpu_mem_percent": 100.0 * mem.used / max(1, mem.total),
                        "gpu_temp_c": float(temp),
                        "gpu_power_w": float(power),
                    }
                )
            except Exception:
                pass
        self._samples.append(rec)

    def _loop(self) -> None:
        # Prime cpu_percent (it returns a delta since last call).
        if _PSUTIL_OK:
            psutil.cpu_percent(interval=None)
        while not self._stop_evt.is_set():
            try:
                self._sample()
            except Exception:
                pass
            self._stop_evt.wait(self.interval)

    # -------- lifecycle -------------------------------------------------
    def start(self) -> None:
        self._samples = []
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        if self._thread is None:
            return self.aggregate()
        self._stop_evt.set()
        self._thread.join(timeout=self.interval * 2)
        self._thread = None
        # One final sample so very short epochs aren't empty.
        if not self._samples:
            try:
                self._sample()
            except Exception:
                pass
        return self.aggregate()

    # -------- aggregate -------------------------------------------------
    def aggregate(self) -> dict[str, float]:
        out: dict[str, float] = {"n_samples": float(len(self._samples))}
        if not self._samples:
            return out
        keys: set[str] = set()
        for s in self._samples:
            keys.update(s.keys())
        keys.discard("ts")
        for k in keys:
            vals: list[float] = []
            for s in self._samples:
                v = s.get(k)
                if isinstance(v, (int, float)) and v == v:  # not NaN
                    vals.append(float(v))
            if vals:
                out[f"{k}_mean"] = sum(vals) / len(vals)
                out[f"{k}_max"] = max(vals)
                out[f"{k}_min"] = min(vals)
        return out
