"""
Evaluate a trained segmentation model on a validation set.

Computes per-sample and aggregate metrics, saves a CSV with detailed
results for paper-ready analysis.

Usage:
    python scripts/evaluate.py \
        --data-root /path/to/adapted_or_raw_data \
        --splits /path/to/splits/val.json \
        --ckpt runs/segmentation/checkpoints/best.pt \
        --config configs/default.yaml \
        --output-dir runs/segmentation/eval

Output:
    <output-dir>/
        eval_metrics.csv         — per-sample IoU, Dice, Precision, Recall, F1
        eval_summary.json        — aggregate mean ± std
        predictions/             — predicted masks (optional)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from tqdm import tqdm

from data import build_transforms
from data.datasets import _REGISTRY, _load_image, _load_mask
from data.preprocessing import derive_box_from_mask, derive_negative_points_from_mask, derive_points_from_mask
from models import ModelConfig, ScleraSAMSegmenter, ScleraVLMSegmenter
from training.losses import CombinedSegLoss
from training.metrics import iou as compute_iou
from training.metrics import dice as compute_dice
from training.metrics import precision_recall_f1, pixel_accuracy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate model on validation set.")
    p.add_argument("--data-root", required=True,
                    help="Root folder with data (adapted .pt or raw datasets).")
    p.add_argument("--splits", required=True,
                    help="Path to val.json (from make_splits.py).")
    p.add_argument("--ckpt", required=True,
                    help="Path to model checkpoint (.pt).")
    p.add_argument("--config", default="configs/default.yaml",
                    help="Config file.")
    p.add_argument("--output-dir", default="eval_output",
                    help="Output directory for results.")
    p.add_argument("--model-type", default="vlm", choices=["vlm", "sam"],
                    help="Model architecture: vlm or sam")
    p.add_argument("--save-predictions", action="store_true",
                    help="Save predicted masks as PNG.")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Load checkpoint.
    print(f"Loading checkpoint from {args.ckpt} ...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt.get("cfg", cfg)
    if args.model_type == "sam":
        model = ScleraSAMSegmenter(
            sam_checkpoint=ckpt_cfg.get("model", {}).get("sam_checkpoint", "checkpoints/sam_vit_b.pth"),
            text_encoder=ckpt_cfg.get("model", {}).get("text_encoder", "biomedclip"),
            text_freeze=True,
            freeze_image_encoder=True,
        ).to(device)
    else:
        mcfg = ModelConfig(
            backbone=ckpt_cfg.get("model", {}).get("backbone", "swin"),
            swin_variant=ckpt_cfg.get("model", {}).get("swin_variant", "tiny"),
            pretrained=False,
            use_gsc_fue=ckpt_cfg.get("model", {}).get("use_gsc_fue", True),
            use_murf=ckpt_cfg.get("model", {}).get("use_murf", False),
            murf_scales=tuple(ckpt_cfg.get("model", {}).get("murf_scales", [384, 512, 768])),
            text_encoder=ckpt_cfg.get("model", {}).get("text_encoder", "biomedclip"),
            text_freeze=True,
            sam_checkpoint=ckpt_cfg.get("model", {}).get("sam_checkpoint"),
            fusion_n_layers=ckpt_cfg.get("model", {}).get("fusion", {}).get("n_layers", 2),
            fusion_n_heads=ckpt_cfg.get("model", {}).get("fusion", {}).get("n_heads", 8),
            fusion_pool_size=ckpt_cfg.get("model", {}).get("fusion", {}).get("pool_size", 8),
            decoder_stages=tuple(ckpt_cfg.get("model", {}).get("fusion", {}).get("decoder_stages", [2, 3])),
            image_size=cfg.get("data", {}).get("image_size", 512),
        )
        model = ScleraVLMSegmenter(mcfg).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    print("Model loaded.")

    # Load val samples.
    with open(args.splits) as f:
        val_samples = json.load(f)
    print(f"Evaluating on {len(val_samples)} validation samples ...")

    # Pre-build transforms for the data root.
    is_adapted = (Path(args.data_root) / "manifest.json").exists()
    image_size = cfg.get("data", {}).get("image_size", 512)
    text_template = cfg.get("prompts", {}).get(
        "text_template", "sclera region of the human eye"
    )
    max_points = cfg.get("prompts", {}).get("n_points", 4)
    tf = build_transforms(image_size=image_size, augment=False)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prob_dir = out_dir / "Predictions"
    bin_dir = out_dir / "Binarised"
    overlay_dir = out_dir / "Overlays"
    if args.save_predictions:
        prob_dir.mkdir(exist_ok=True)
        bin_dir.mkdir(exist_ok=True)
        overlay_dir.mkdir(exist_ok=True)

    metrics_csv_path = out_dir / "eval_metrics.csv"
    csv_fields = [
        "sample", "dataset", "iou", "dice", "precision", "recall",
        "f1", "pixel_acc", "loss_total", "loss_dice", "loss_bce",
        "loss_boundary",
    ]

    all_metrics: dict[str, list[float]] = {
        "iou": [], "dice": [], "precision": [], "recall": [],
        "f1": [], "pixel_acc": [],
    }
    loss_fn = CombinedSegLoss(
        dice_weight=cfg.get("loss", {}).get("dice_weight", 1.0),
        bce_weight=cfg.get("loss", {}).get("bce_weight", 1.0),
        boundary_weight=cfg.get("loss", {}).get("boundary_weight", 0.5),
    )

    with open(metrics_csv_path, "w", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=csv_fields)
        writer.writeheader()

        for i, s in enumerate(tqdm(val_samples, desc="Evaluating")):
            t0 = time.time()

            if is_adapted:
                pt = torch.load(s["pt_path"], map_location="cpu", weights_only=True)
                img_t = pt["image"].unsqueeze(0).to(device)
                mask_t = pt["mask"].unsqueeze(0).to(device)
                box = pt["box"].unsqueeze(0).to(device)
                pts = pt["points"].unsqueeze(0).to(device)
                lbl = pt["point_labels"].unsqueeze(0).to(device)
                text = [text_template]
            else:
                img = _load_image(s["image_path"])
                mask_arr = _load_mask(s["mask_path"])
                out_tf = tf(image=img, mask=mask_arr)
                img_t = out_tf["image"].unsqueeze(0).to(device)
                mask_tn = out_tf["mask"].float()
                if mask_tn.ndim == 2:
                    mask_tn = mask_tn.unsqueeze(0)
                mask_t = mask_tn.unsqueeze(0).to(device)
                mask_np = mask_tn.squeeze(0).cpu().numpy().astype(np.uint8)
                box_l = derive_box_from_mask(mask_np)
                if box_l is None:
                    H, W = mask_np.shape
                    box_l = [0, 0, W - 1, H - 1]
                n_pos = max_points // 2
                pos_pts = derive_points_from_mask(mask_np, max_points=n_pos)
                neg_pts = derive_negative_points_from_mask(mask_np, n_neg=n_pos)
                all_pts = pos_pts + neg_pts
                all_labels = [1.0] * len(pos_pts) + [0.0] * len(neg_pts)
                pts_arr = np.full((max_points, 2), -1, dtype=np.float32)
                labels = np.full((max_points,), -1, dtype=np.float32)
                for j, (x, y) in enumerate(all_pts):
                    if j >= max_points:
                        break
                    pts_arr[j] = [x, y]
                    labels[j] = all_labels[j]
                box = torch.tensor(box_l, dtype=torch.float32).unsqueeze(0).to(device)
                pts = torch.from_numpy(pts_arr).unsqueeze(0).to(device)
                lbl = torch.from_numpy(labels).unsqueeze(0).to(device)
                text = [text_template]

            logits = model(
                image=img_t, boxes=box, points=pts,
                point_labels=lbl, texts=text,
            )
            loss, parts = loss_fn(logits, mask_t)

            # Metrics (threshold at 0.5).
            iou_v = float(compute_iou(logits, mask_t))
            dice_v = float(compute_dice(logits, mask_t))
            prec, rec, f1 = precision_recall_f1(logits, mask_t)
            pa = float(pixel_accuracy(logits, mask_t))

            all_metrics["iou"].append(iou_v)
            all_metrics["dice"].append(dice_v)
            all_metrics["precision"].append(float(prec))
            all_metrics["recall"].append(float(rec))
            all_metrics["f1"].append(float(f1))
            all_metrics["pixel_acc"].append(pa)

            row = {
                "sample": s.get("uid", s.get("image_path", str(i))),
                "dataset": s.get("dataset", "unknown"),
                "iou": round(iou_v, 6),
                "dice": round(dice_v, 6),
                "precision": round(float(prec), 6),
                "recall": round(float(rec), 6),
                "f1": round(float(f1), 6),
                "pixel_acc": round(pa, 6),
                "loss_total": round(float(loss), 6),
                "loss_dice": round(float(parts["dice"]), 6),
                "loss_bce": round(float(parts["bce"]), 6),
                "loss_boundary": round(float(parts["boundary"]), 6),
            }
            writer.writerow(row)

            if args.save_predictions:
                prob = torch.sigmoid(logits)[0, 0].cpu().numpy()  # (512, 512)
                pred_bin = (prob > 0.5).astype(np.uint8) * 255
                uid_s = s.get("uid", f"sample_{i:05d}")
                import cv2
                cv2.imwrite(str(prob_dir / f"{uid_s}.png"), (prob * 255).astype(np.uint8))
                cv2.imwrite(str(bin_dir / f"{uid_s}.png"), pred_bin)
                # Overlay on original image.
                orig_path = s.get("image_path", "")
                if orig_path:
                    orig = cv2.imread(orig_path, cv2.IMREAD_COLOR)
                    if orig is not None:
                        H0, W0 = orig.shape[:2]
                        s_ = 512.0 / float(max(H0, W0))
                        H_scaled, W_scaled = int(H0 * s_), int(W0 * s_)
                        # PadIfNeeded centers the content; remove the centering offset.
                        x_off = (512 - W_scaled) // 2
                        y_off = (512 - H_scaled) // 2
                        pred_crop = cv2.resize(
                            prob[y_off:y_off+H_scaled, x_off:x_off+W_scaled], (W0, H0),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        overlay = orig.copy()
                        overlay[pred_crop > 0.5] = [0, 255, 0]
                        blend = cv2.addWeighted(orig, 0.6, overlay, 0.4, 0)

                        # Draw bounding box and SAM points (convert from padded to original coords).
                        box_cpu = box[0].cpu().tolist()
                        pts_cpu = pts[0].cpu().numpy()
                        lbl_cpu = lbl[0].cpu().numpy()

                        def _p2o(px: float, py: float) -> tuple[int, int]:
                            ox = int(round((px - x_off) / s_)) if s_ > 0 else int(round(px))
                            oy = int(round((py - y_off) / s_)) if s_ > 0 else int(round(py))
                            return max(0, min(ox, W0 - 1)), max(0, min(oy, H0 - 1))

                        obox = [
                            max(0, min(int(round((box_cpu[0] - x_off) / s_)), W0 - 1)),
                            max(0, min(int(round((box_cpu[1] - y_off) / s_)), H0 - 1)),
                            max(0, min(int(round((box_cpu[2] - x_off) / s_)), W0 - 1)),
                            max(0, min(int(round((box_cpu[3] - y_off) / s_)), H0 - 1)),
                        ]
                        if obox[2] > obox[0] and obox[3] > obox[1]:
                            cv2.rectangle(blend, (obox[0], obox[1]), (obox[2], obox[3]),
                                          (0, 0, 255), 2)

                        for j in range(len(lbl_cpu)):
                            if lbl_cpu[j] < 0:
                                continue
                            ox, oy = _p2o(pts_cpu[j, 0], pts_cpu[j, 1])
                            color = (255, 255, 0) if lbl_cpu[j] > 0 else (0, 0, 255)
                            cv2.circle(blend, (ox, oy), 5, color, -1)

                        cv2.imwrite(str(overlay_dir / f"{uid_s}.overlay.png"), blend)

    # Summary.
    summary = {}
    for k, vals in all_metrics.items():
        arr = np.array(vals)
        summary[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "median": float(np.median(arr)),
        }
    summary["n_samples"] = len(val_samples)
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nEvaluation summary ({len(val_samples)} samples):")
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k}: mean={v['mean']:.4f} ± {v['std']:.4f}  "
                  f"[{v['min']:.4f}, {v['max']:.4f}]")
    print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()
