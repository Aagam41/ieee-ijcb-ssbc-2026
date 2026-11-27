"""
Atomic full-state checkpointing for crash-safe resume.

What gets saved (so resume is bit-exact when possible):
- model state dict (excluding frozen params, to keep size small —
  frozen weights are reloaded fresh from the pretrained source)
- optimizer state
- LR scheduler state
- AMP GradScaler state (if used)
- RNG states (Python random, NumPy, torch CPU + CUDA)
- epoch index, best metric so far, run_id
- the cfg dict that produced the run (for debugging mismatches)

Atomicity: writes to <path>.tmp then `os.replace` to the final path.
`os.replace` is atomic on POSIX, so a crash mid-write leaves the
previous good checkpoint intact.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


# ------------------------------ RNG -----------------------------------
def collect_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# ----------------------- model state filtering ------------------------
def trainable_state_dict(model: nn.Module) -> dict:
    """Return state_dict containing only trainable params + all buffers.

    Frozen pretrained weights (e.g. BiomedCLIP text tower) are NOT saved —
    they're reloaded from the pretrained source on every resume. This
    keeps each checkpoint small (drives like Drive are slow to write to).
    Trade-off: if you change `text_freeze: false` between runs, the
    previously frozen params won't have their state in the checkpoint.
    """
    sd = model.state_dict()
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    return {k: v for k, v in sd.items() if k not in frozen}


# ----------------------------- save / load ----------------------------
def atomic_save(state: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def make_checkpoint(
    model: nn.Module,
    optim: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_metric: float,
    cfg: dict,
    run_id: str,
    extra: dict | None = None,
) -> dict:
    return {
        "model": trainable_state_dict(model),
        "optim": optim.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": collect_rng_state(),
        "epoch": epoch,
        "best_metric": best_metric,
        "cfg": cfg,
        "run_id": run_id,
        "extra": extra or {},
    }


def restore_checkpoint(
    ckpt: dict,
    model: nn.Module,
    optim: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
) -> dict:
    """Mutates the model/optim/scheduler in place. Returns book-keeping fields."""
    if "model" in ckpt:
        # strict=False so frozen-but-now-fresh-loaded params don't error.
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        # Only warn about unexpected — missing keys are expected (frozen weights
        # were excluded on save).
        if unexpected:
            import warnings
            warnings.warn(
                f"Checkpoint had {len(unexpected)} unexpected keys: {unexpected[:5]}",
                stacklevel=2,
            )
    if optim is not None and ckpt.get("optim") is not None:
        optim.load_state_dict(ckpt["optim"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if "rng" in ckpt:
        restore_rng_state(ckpt["rng"])
    return {
        "epoch": ckpt.get("epoch", -1),
        "best_metric": ckpt.get("best_metric", 0.0),
        "run_id": ckpt.get("run_id"),
    }
