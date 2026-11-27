"""
Batch inference on a folder of images.

For each image, applies YOLO box detection (optional), runs the
segmentation model, and saves probabilistic PNG + binary mask +
optional overlay visualisation.

Usage:
    python scripts/run_inference.py \
        --input-folder /path/to/images \
        --output-folder /path/to/output \
        --ckpt runs/segmentation/checkpoints/best.pt \
        --yolo runs/yolo/sclera_yolo/weights/best.pt \
        --config configs/default.yaml

Output structure:
    <output-folder>/
        Predictions/
            image_name.png          (probabilistic mask [0,255])
        Binarised/
            image_name.png          (binary mask {0,255})
        Overlays/
            image_name.overlay.png  (debug visualisation, optional)
        inference_log.csv           (per-image timing + box info)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from tqdm import tqdm

from data.transforms import build_transforms
from data.preprocessing import derive_points_inside_box, detect_eye_side_from_filename
from models import ModelConfig, ScleraSAMSegmenter, ScleraVLMSegmenter


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch inference on image folder.")
    p.add_argument("--input-folder", required=True,
                    help="Folder with input images (jpg/png).")
    p.add_argument("--output-folder", required=True,
                    help="Folder for predictions and overlays.")
    p.add_argument("--ckpt", required=True,
                    help="Path to segmentation model checkpoint (.pt).")
    p.add_argument("--yolo", default=None,
                    help="Path to YOLO weights for box detection (optional).")
    p.add_argument("--config", default="configs/default.yaml",
                    help="Config file with model settings.")
    p.add_argument("--model-type", default="vlm", choices=["vlm", "sam"],
                    help="Model architecture: vlm or sam")
    p.add_argument("--image-size", type=int, default=512,
                    help="Model input size.")
    p.add_argument("--text", default="sclera region of the human eye, "
                    "the white area surrounding the iris",
                    help="Text prompt.")
    p.add_argument("--n-points", type=int, default=2,
                    help="Number of prompt points to derive from box.")
    p.add_argument("--overlays", action="store_true",
                    help="Save overlay visualisations.")
    p.add_argument("--device", default="cuda",
                    help="Device (cuda or cpu).")
    p.add_argument("--eye-side", choices=["left", "right", "auto", "none"],
                    default="auto",
                    help="Eye side for smart point placement. "
                         "'auto' detects from filename (SBVPI/MOBIUS pattern). "
                         "'none' uses default central straddle.")
    return p.parse_args()


def predict_box_yolo(image_path: str, weights: str, image_size: int) -> list[int]:
    from ultralytics import YOLO
    yolo = YOLO(weights)
    res = yolo.predict(image_path, imgsz=image_size, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        img = cv2.imread(image_path)
        H, W = img.shape[:2]
        return [0, 0, W - 1, H - 1]
    boxes = res.boxes
    confs = boxes.conf.cpu().numpy()
    idx = int(np.argmax(confs))
    xyxy = boxes.xyxy.cpu().numpy()[idx].astype(int).tolist()
    return xyxy


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load model.
    print(f"Loading checkpoint from {args.ckpt} ...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg", {})
    if args.model_type == "sam":
        model = ScleraSAMSegmenter(
            sam_checkpoint=cfg.get("model", {}).get("sam_checkpoint", "checkpoints/sam_vit_b.pth"),
            text_encoder=cfg.get("model", {}).get("text_encoder", "biomedclip"),
            text_freeze=True,
            freeze_image_encoder=True,
        ).to(device)
    else:
        mcfg = ModelConfig(
            backbone=cfg.get("model", {}).get("backbone", "swin"),
            swin_variant=cfg.get("model", {}).get("swin_variant", "tiny"),
            pretrained=False,
            use_gsc_fue=cfg.get("model", {}).get("use_gsc_fue", True),
            use_murf=cfg.get("model", {}).get("use_murf", False),
            murf_scales=tuple(cfg.get("model", {}).get("murf_scales", [384, 512, 768])),
            text_encoder=cfg.get("model", {}).get("text_encoder", "biomedclip"),
            text_freeze=True,
            sam_checkpoint=cfg.get("model", {}).get("sam_checkpoint"),
            fusion_n_layers=cfg.get("model", {}).get("fusion", {}).get("n_layers", 2),
            fusion_n_heads=cfg.get("model", {}).get("fusion", {}).get("n_heads", 8),
            fusion_pool_size=cfg.get("model", {}).get("fusion", {}).get("pool_size", 8),
            decoder_stages=tuple(cfg.get("model", {}).get("fusion", {}).get("decoder_stages", [2, 3])),
            image_size=args.image_size,
        )
        model = ScleraVLMSegmenter(mcfg).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    print("Model loaded.")

    # Setup output dirs.
    out = Path(args.output_folder)
    pred_dir = out / "Predictions"
    bin_dir = out / "Binarised"
    overlay_dir = out / "Overlays"
    pred_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)
    if args.overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    # Image extensions.
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = sorted(
        p for p in Path(args.input_folder).iterdir()
        if p.suffix.lower() in exts
    )
    if not image_paths:
        print(f"No images found in {args.input_folder}")
        return
    print(f"Found {len(image_paths)} images. Processing ...")

    tf = build_transforms(image_size=args.image_size, augment=False)
    log_rows: list[dict[str, Any]] = []

    for img_path in tqdm(image_paths, desc="Inference"):
        t0 = time.time()

        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H0, W0 = img_rgb.shape[:2]
        out_tf = tf(image=img_rgb, mask=np.zeros((H0, W0), dtype=np.uint8))
        img_t = out_tf["image"].unsqueeze(0).to(device)
        H, W = img_t.shape[-2:]

        # Bounding box.
        scale = float(args.image_size) / float(max(H0, W0))
        if args.yolo:
            box = predict_box_yolo(str(img_path), args.yolo, args.image_size)
            box = [int(box[0] * scale), int(box[1] * scale),
                   int(box[2] * scale), int(box[3] * scale)]
        else:
            box = [0, 0, W - 1, H - 1]

        # Clamp box to valid image bounds BEFORE deriving points.
        x0c = max(0, min(box[0], W - 1))
        y0c = max(0, min(box[1], H - 1))
        x1c = max(0, min(box[2], W - 1))
        y1c = max(0, min(box[3], H - 1))
        box = [x0c, y0c, x1c, y1c]

        # Detect eye side from filename for smart point placement.
        eye_side = None
        if args.eye_side == "auto":
            eye_side = detect_eye_side_from_filename(str(img_path))
        elif args.eye_side in ("left", "right"):
            eye_side = args.eye_side

        # Prompt points — positive and negative.
        n_pos = min(2, args.n_points)
        pts = derive_points_inside_box(box, n_points=n_pos, eye_side=eye_side)
        cx = (box[0] + box[2]) // 2
        bw = box[2] - box[0]

        # Negative points: place iris-side or center based on eye_side.
        if eye_side == "left":
            # Iris on RIGHT → negative at 70% and 85% of box width
            neg_xs = [int(box[0] + bw * 0.70), int(box[0] + bw * 0.85)]
        elif eye_side == "right":
            # Iris on LEFT → negative at 15% and 30% of box width
            neg_xs = [int(box[0] + bw * 0.15), int(box[0] + bw * 0.30)]
        else:
            # Default: box center (iris) and above box (eyelid)
            neg_xs = [cx, cx]

        neg_ys = [
            box[1] + (box[3] - box[1]) // 2,
            max(0, box[1] - 20),
        ]
        neg_pts = list(zip(neg_xs, neg_ys))

        all_pts = list(pts) + neg_pts
        pts_arr = np.full((4, 2), -1, dtype=np.float32)
        lbl_arr = np.full((4,), -1, dtype=np.float32)
        for i, (x, y) in enumerate(all_pts):
            if i >= 4:
                break
            pts_arr[i] = [float(x), float(y)]
            lbl_arr[i] = 1.0 if i < len(pts) else 0.0

        box_t = torch.tensor(box, dtype=torch.float32).unsqueeze(0).to(device)
        pts_t = torch.from_numpy(pts_arr).unsqueeze(0).to(device)
        lbl_t = torch.from_numpy(lbl_arr).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(
                image=img_t, boxes=box_t,
                points=pts_t, point_labels=lbl_t,
                texts=[args.text],
            )
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

        # Box clamping: zero out predictions outside the box.
        if box != [0, 0, W - 1, H - 1] and box[0] < box[2] and box[1] < box[3]:
            box_mask = np.ones((H, W), dtype=np.float32)
            box_mask[:y0c, :] = 0.0
            box_mask[y1c + 1:, :] = 0.0
            box_mask[:, :x0c] = 0.0
            box_mask[:, x1c + 1:] = 0.0
            prob = prob * box_mask

        pred = (prob > 0.5).astype(np.uint8) * 255

        stem = img_path.stem
        # Probabilistic.
        cv2.imwrite(str(pred_dir / f"{stem}.png"),
                     (prob * 255).astype(np.uint8))
        # Binary.
        cv2.imwrite(str(bin_dir / f"{stem}.png"), pred)

        # Overlay.
        if args.overlays:
            if scale < 1.0:
                rh, rw = int(round(H0 * scale)), int(round(W0 * scale))
                scaled = cv2.resize(img_rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
            else:
                rh, rw = H0, W0
                scaled = img_rgb
            x_off = (W - rw) // 2
            y_off = (H - rh) // 2
            canvas = np.full((H, W, 3), 0, dtype=np.uint8)
            canvas[y_off:y_off+rh, x_off:x_off+rw] = scaled
            canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
            overlay = canvas_bgr.copy()
            overlay[pred > 0] = [0, 255, 0]
            blend = cv2.addWeighted(canvas_bgr, 0.6, overlay, 0.4, 0)
            cv2.rectangle(blend, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
            for i, (x, y) in enumerate(all_pts):
                if i >= 4 or lbl_arr[i] < 0:
                    continue
                color = (255, 255, 0) if lbl_arr[i] > 0 else (0, 0, 255)
                cv2.circle(blend, (int(x), int(y)), 4, color, -1)
            cv2.imwrite(str(overlay_dir / f"{stem}.overlay.png"), blend)

        elapsed = time.time() - t0
        log_rows.append({
            "image": img_path.name,
            "image_path": str(img_path),
            "width": W0,
            "height": H0,
            "box": str(box),
            "n_points": len(pts),
            "inference_sec": round(elapsed, 3),
        })

    # Write log.
    log_path = out / "inference_log.csv"
    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "image", "image_path", "width", "height",
            "box", "n_points", "inference_sec",
        ])
        w.writeheader()
        w.writerows(log_rows)
    print(f"Done. {len(log_rows)} images processed. Results in {out}.")


if __name__ == "__main__":
    main()
