"""Two-stage semi-supervised training loop with CSV metrics logging.

Logs three CSV files per run under `logs/<stage>_<run_id>/`:
  steps.csv  — one row per training step
  epochs.csv — one row per epoch (with system metrics)
  run.csv    — one-row summary of the run

Resume rules (unchanged from previous):
  --ckpt_in <path>              : weights only, fresh optimizer + schedule
  --ckpt_in <path> --resume     : continue same stage (weights + opt + epoch)
"""

from __future__ import annotations
import argparse
import os
import sys
import time
from contextlib import nullcontext
from itertools import cycle

import torch
from torch.optim import AdamW
from tqdm import tqdm

from config import CONFIG
from data_sources import LABELED_SOURCES, UNLABELED_SOURCES
from model import EnhancedU2Net
from losses import SupervisedComposite, consistency_l2
from augmentations import TTransform
from dataset import build_train_loaders
from metrics_logger import RunLogger


# ---------------------------------------------------------------------------
def _flatten_unlabeled(batch: torch.Tensor):
    B, k, C, H, W = batch.shape
    return batch.view(B * k, C, H, W), B, k


def _averaged_pseudo_label(probs: torch.Tensor, B: int, k: int) -> torch.Tensor:
    _, C, H, W = probs.shape
    grouped = probs.view(B, k, C, H, W)
    avg = grouped.mean(dim=1, keepdim=True)
    return avg.expand(-1, k, -1, -1, -1).reshape(B * k, C, H, W)


def _setup_perf_globals(cfg) -> None:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = bool(cfg.cudnn_benchmark)
        if cfg.tf32:
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True


def _maybe_compile(model: torch.nn.Module, cfg) -> torch.nn.Module:
    if not cfg.use_compile:
        return model
    if not hasattr(torch, "compile"):
        print("torch.compile not available; running eager.")
        return model
    try:
        compiled = torch.compile(model, mode=cfg.compile_mode)
        print(f"torch.compile enabled (mode={cfg.compile_mode}).")
        return compiled
    except Exception as e:
        print(f"torch.compile failed ({e}); falling back to eager.")
        return model


def _autocast_ctx(cfg, device: torch.device):
    if not cfg.use_amp or device.type != "cuda":
        return nullcontext()
    dtype = {"bfloat16": torch.bfloat16,
             "float16":  torch.float16}[cfg.amp_dtype]
    return torch.autocast(device_type="cuda", dtype=dtype)


def _to_device(t: torch.Tensor, device: torch.device, channels_last: bool,
               non_blocking: bool = True) -> torch.Tensor:
    t = t.to(device, non_blocking=non_blocking)
    if channels_last and t.dim() == 4:
        t = t.contiguous(memory_format=torch.channels_last)
    return t


def _strip_compile_prefix(sd: dict) -> dict:
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def _load_checkpoint(ckpt_path: str, model: torch.nn.Module, device,
                     resume: bool, current_stage: str):
    if not (ckpt_path and os.path.isfile(ckpt_path)):
        return 1, None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if not (isinstance(ckpt, dict) and "model" in ckpt):
        sd = ckpt if isinstance(ckpt, dict) else {}
        model.load_state_dict(_strip_compile_prefix(sd))
        print(f"Loaded weights only (legacy checkpoint): {ckpt_path}")
        if resume:
            print("WARNING: --resume requested but checkpoint has no optimizer/epoch. "
                  "Training will start at epoch 1 with a fresh optimizer.")
        return 1, None

    model.load_state_dict(_strip_compile_prefix(ckpt["model"]))
    print(f"Loaded model weights from: {ckpt_path}")

    if not resume:
        return 1, None

    saved_stage = ckpt.get("stage")
    if saved_stage is not None and saved_stage != current_stage:
        print(f"WARNING: checkpoint was for stage='{saved_stage}', "
              f"but you're running stage='{current_stage}'. "
              f"Optimizer momentum may not transfer cleanly — consider running "
              f"WITHOUT --resume.")
    saved_optim = ckpt.get("optimizer")
    saved_epoch = int(ckpt.get("epoch", 0))
    start_epoch = saved_epoch + 1
    print(f"Resuming at epoch {start_epoch} "
          f"(checkpoint completed epoch {saved_epoch}).")
    return start_epoch, saved_optim


def _save_checkpoint(path: str, model, optim, epoch: int,
                     stage: str, epochs_total: int) -> None:
    sd = _strip_compile_prefix(model.state_dict())
    torch.save({
        "model": sd,
        "optimizer": optim.state_dict(),
        "epoch": epoch,
        "stage": stage,
        "epochs_total": epochs_total,
    }, path)


# ---------------------------------------------------------------------------
def train_one_stage(stage: str, args):
    assert stage in ("sslds", "sslss"), f"Unknown stage {stage}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CONFIG
    cfg.epochs = args.epochs

    _setup_perf_globals(cfg)

    if device.type == "cuda":
        try:
            name = torch.cuda.get_device_name(0)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {name}  ({mem_gb:.1f} GB)")
        except Exception:
            pass

    # ---- data ---------------------------------------------------------------
    labeled_loader, unlabeled_loader = build_train_loaders(
        LABELED_SOURCES, UNLABELED_SOURCES, cfg)
    n_labeled = len(labeled_loader.dataset)
    n_unlabeled = len(unlabeled_loader.dataset)
    print(f"[{stage}] labeled batches/epoch: {len(labeled_loader)}, "
          f"unlabeled batches/epoch: {len(unlabeled_loader)}")

    # ---- model --------------------------------------------------------------
    model = EnhancedU2Net(in_ch=cfg.in_channels, out_ch=cfg.num_classes).to(device)
    if cfg.use_channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        print("Memory format: channels_last")

    start_epoch, saved_optim_state = _load_checkpoint(
        args.ckpt_in, model, device, resume=args.resume, current_stage=stage)

    model = _maybe_compile(model, cfg)

    # ---- optim & loss -------------------------------------------------------
    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if saved_optim_state is not None:
        try:
            opt.load_state_dict(saved_optim_state)
            print("Restored optimizer state.")
        except Exception as e:
            print(f"Optimizer restore failed ({e}); continuing with fresh optimizer.")

    sup_loss_fn = SupervisedComposite(lambda1=cfg.lambda1, lambda2=cfg.lambda2)

    # ---- metrics logger -----------------------------------------------------
    log_root = getattr(args, "log_root", "logs")
    run_id = getattr(args, "run_id", None)
    logger = RunLogger(log_root=log_root, stage=stage,
                       **({"run_id": run_id} if run_id else {}))
    logger.write_run_header(cfg, n_labeled=n_labeled, n_unlabeled=n_unlabeled,
                            epochs_target=args.epochs)
    print(f"Logging to: {logger.run_dir}")

    # ---- training loop ------------------------------------------------------
    n_steps = max(len(labeled_loader), len(unlabeled_loader))
    os.makedirs(os.path.dirname(args.ckpt_out) or ".", exist_ok=True)

    autocast = lambda: _autocast_ctx(cfg, device)

    if start_epoch > args.epochs:
        print(f"Already at or past epoch {args.epochs}; nothing to do.")
        logger.finalize_run(epochs_completed=start_epoch - 1, final_means={})
        logger.close()
        return args.ckpt_out

    last_epoch_summary: dict = {}

    for epoch in range(start_epoch, args.epochs + 1):
        alpha = min(1.0, max(0.0, epoch / max(1, args.epochs)))
        lam_u = cfg.lambda_u_slope * epoch
        lam_ss = cfg.lambda_ss_slope * epoch if stage == "sslss" else 0.0
        lambdas = {
            "lambda_u": lam_u,
            "lambda_ss": lam_ss,
            "lambda3_dice": 1.0 - alpha,
            "lambda4_surface": alpha,
        }

        logger.epoch_begin(epoch)
        model.train()
        running = {"sup": 0.0, "u": 0.0, "ss": 0.0, "total": 0.0}

        lab_iter = cycle(labeled_loader)
        unl_iter = cycle(unlabeled_loader)

        pbar = tqdm(range(n_steps), desc=f"[{stage}] epoch {epoch}/{args.epochs}")
        for step_in_epoch in pbar:
            t_step = time.monotonic()

            # ---- supervised forward + loss (with components) ----
            x_l, y_l = next(lab_iter)
            x_l = _to_device(x_l, device, cfg.use_channels_last)
            y_l = y_l.to(device, non_blocking=True)

            with autocast():
                fuse_l, sides_l = model(x_l)
                loss_sup, loss_ce, loss_ba, loss_dl, loss_sl = sup_loss_fn(
                    fuse_l, sides_l, y_l, epoch, args.epochs,
                    return_components=True)

            # ---- unsupervised: SSLD branch ----
            x_u_block = next(unl_iter)
            x_u_flat, B, k = _flatten_unlabeled(x_u_block)
            x_u_flat = _to_device(x_u_flat, device, cfg.use_channels_last)

            with autocast():
                fuse_u, _ = model(x_u_flat)
                probs_u = torch.sigmoid(fuse_u)
                pseudo_u = _averaged_pseudo_label(probs_u, B, k)
                loss_u = consistency_l2(probs_u, pseudo_u)

            # ---- unsupervised: SSL-SS branch (only stage 2) ----
            if stage == "sslss":
                t = TTransform.random(cfg)
                x_u_dense = x_u_flat.contiguous()
                x_t = t.apply(x_u_dense)
                with autocast():
                    fuse_t, _ = model(x_t)
                    probs_t = torch.sigmoid(fuse_t)
                    probs_t_back = t.apply_inverse(probs_t.float()).to(probs_t.dtype)
                    pseudo_ss = _averaged_pseudo_label(probs_t_back, B, k)
                    loss_ss = consistency_l2(probs_t_back, pseudo_ss)
            else:
                loss_ss = torch.tensor(0.0, device=device)

            loss = loss_sup + lam_u * loss_u + lam_ss * loss_ss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            step_seconds = time.monotonic() - t_step

            # ---- logging -----
            losses_dict = {
                "total": float(loss.detach()),
                "sup":   float(loss_sup.detach()),
                "u":     float(loss_u.detach()),
                "ss":    float(loss_ss.detach()) if isinstance(loss_ss, torch.Tensor) else 0.0,
                "sup_ce":       float(loss_ce.detach()),
                "sup_boundary": float(loss_ba.detach()),
                "sup_dice":     float(loss_dl.detach()),
                "sup_surface":  float(loss_sl.detach()) if isinstance(loss_sl, torch.Tensor) else 0.0,
            }
            logger.log_step(
                epoch=epoch, step_in_epoch=step_in_epoch,
                losses=losses_dict, lambdas=lambdas,
                lr=opt.param_groups[0]["lr"],
                step_seconds=step_seconds,
            )

            running["sup"]   += losses_dict["sup"]
            running["u"]     += losses_dict["u"]
            running["ss"]    += losses_dict["ss"]
            running["total"] += losses_dict["total"]
            pbar.set_postfix({k_: f"{v / max(1, pbar.n + 1):.4f}"
                              for k_, v in running.items()})

        last_epoch_summary = logger.epoch_end(epoch, lambdas)

        # Free fragmented allocator blocks before checkpoint save
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _save_checkpoint(args.ckpt_out, model, opt, epoch, stage, args.epochs)
        print(f"[{stage}] saved → {args.ckpt_out}  (epoch {epoch}/{args.epochs})")

    logger.finalize_run(epochs_completed=args.epochs, final_means=last_epoch_summary)
    logger.close()

    return args.ckpt_out


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("sslds", "sslss"), required=True)
    p.add_argument("--ckpt_in", default=None)
    p.add_argument("--ckpt_out", required=True)
    p.add_argument("--epochs", type=int, default=CONFIG.epochs)
    p.add_argument("--resume", action="store_true",
                   help="Continue same stage from --ckpt_in (resume optimizer "
                        "+ epoch counter). Don't use this for sslds → sslss.")
    p.add_argument("--log_root", default="logs",
                   help="Directory to write CSV metric logs under.")
    p.add_argument("--run_id", default=None,
                   help="Override run identifier. Default = current timestamp.")
    args = p.parse_args()

    if args.stage == "sslss" and not args.ckpt_in:
        print("Note: SSL-SS without a stage-1 checkpoint starts from scratch (not recommended).",
              file=sys.stderr)

    if args.resume and not args.ckpt_in:
        print("ERROR: --resume requires --ckpt_in.", file=sys.stderr)
        sys.exit(2)

    train_one_stage(args.stage, args)


if __name__ == "__main__":
    main()
