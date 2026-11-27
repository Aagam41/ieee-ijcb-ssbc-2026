# benchmark_inference.py
# Measures per-image inference time for the SSBC submission.
# Usage:
#   python benchmark_inference.py --ckpt checkpoints/sslss.pt \
#                                 --test_root /path/to/test/images \
#                                 --n_images 200 \
#                                 --out_dir /tmp/bench_out

import argparse, os, sys, time, glob, json, statistics
from pathlib import Path
import numpy as np
import torch
import cv2

sys.path.insert(0, os.getcwd())
from model import EnhancedU2Net
from dataset import letterbox

# ---- CLI ----
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt",      required=True)
ap.add_argument("--test_root", required=True, help="dir with input images (recursive)")
ap.add_argument("--n_images",  type=int, default=200)
ap.add_argument("--out_dir",   default="/tmp/bench_out", help="where to write masks")
ap.add_argument("--input_size",type=int, default=256, help="letterbox target")
ap.add_argument("--out_size",  type=int, nargs=2, default=[400, 300], help="SSBC submission size W H")
ap.add_argument("--warmup",    type=int, default=10)
ap.add_argument("--no_compile",action="store_true", help="skip torch.compile (faster cold start)")
args = ap.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- hardware report ----
print("="*72)
print("Hardware:")
if device.type == "cuda":
    p = torch.cuda.get_device_properties(0)
    print(f"  GPU              : {p.name}")
    print(f"  VRAM             : {p.total_memory/1e9:.1f} GB")
    print(f"  CUDA capability  : {p.major}.{p.minor}")
    print(f"  CUDA version     : {torch.version.cuda}")
print(f"  PyTorch          : {torch.__version__}")
print(f"  CPU threads      : {torch.get_num_threads()}")
import platform; print(f"  Platform         : {platform.platform()}")
print("="*72)

# ---- model ----
ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
model = EnhancedU2Net(in_ch=3, out_ch=1).to(device).eval()
model.load_state_dict(sd)
model = model.to(memory_format=torch.channels_last)
if not args.no_compile:
    model = torch.compile(model, mode="reduce-overhead")
print(f"Loaded {args.ckpt}  (epoch {ckpt.get('epoch','?')}, stage {ckpt.get('stage','?')})")

n_params = sum(p.numel() for p in model.parameters())
print(f"Model params: {n_params/1e6:.2f} M")

# ---- gather images ----
exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
all_imgs = sorted(p for p in glob.glob(f"{args.test_root}/**/*", recursive=True)
                  if p.lower().endswith(exts))
if len(all_imgs) < args.n_images:
    print(f"Warning: only {len(all_imgs)} images available, requested {args.n_images}")
    args.n_images = len(all_imgs)
imgs = all_imgs[:args.n_images]
print(f"Benchmarking on {len(imgs)} images")

# ---- timing helpers ----
def cuda_sync():
    if device.type == "cuda":
        torch.cuda.synchronize()

# ---- warmup ----
print(f"\nWarmup: {args.warmup} images...")
for i in range(min(args.warmup, len(imgs))):
    img = cv2.imread(imgs[i], cv2.IMREAD_COLOR)
    if img is None: continue
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    padded, scale, pad_t, pad_l = letterbox(rgb, args.input_size, fill=0, interp=cv2.INTER_LINEAR)
    x = torch.from_numpy(padded).permute(2,0,1).float().div(255.).unsqueeze(0).to(device)
    x = x.to(memory_format=torch.channels_last)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        _ = model(x)
cuda_sync()
print("Warmup done.\n")

# ---- main benchmark ----
t_read, t_pre, t_fwd, t_post, t_write, t_total = [], [], [], [], [], []
W_out, H_out = args.out_size

t_run_start = time.perf_counter()
for i, p in enumerate(imgs):
    t0 = time.perf_counter()

    # 1) disk read
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    if img is None: continue
    t1 = time.perf_counter()

    # 2) preprocess: BGR->RGB, letterbox, to-tensor, channels-last, to-device
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h0, w0 = rgb.shape[:2]
    padded, scale, pad_t, pad_l = letterbox(rgb, args.input_size, fill=0, interp=cv2.INTER_LINEAR)
    new_w = max(1, int(round(w0 * scale)))
    new_h = max(1, int(round(h0 * scale)))
    x = torch.from_numpy(padded).permute(2,0,1).float().div(255.).unsqueeze(0).to(device)
    x = x.to(memory_format=torch.channels_last)
    cuda_sync()
    t2 = time.perf_counter()

    # 3) forward
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        fuse, _ = model(x)
    cuda_sync()
    t3 = time.perf_counter()

    # 4) postprocess: sigmoid, un-letterbox, resize to submission size, binarize
    prob = torch.sigmoid(fuse.float())[0, 0].cpu().numpy()
    prob = prob[pad_t:pad_t+new_h, pad_l:pad_l+new_w]
    prob = cv2.resize(prob, (W_out, H_out), interpolation=cv2.INTER_LINEAR)
    mask = (prob > 0.5).astype(np.uint8) * 255
    t4 = time.perf_counter()

    # 5) write
    out_path = os.path.join(args.out_dir, Path(p).stem + ".png")
    cv2.imwrite(out_path, mask)
    t5 = time.perf_counter()

    t_read.append( (t1-t0)*1000 )
    t_pre.append(  (t2-t1)*1000 )
    t_fwd.append(  (t3-t2)*1000 )
    t_post.append( (t4-t3)*1000 )
    t_write.append((t5-t4)*1000 )
    t_total.append((t5-t0)*1000 )

t_run_end = time.perf_counter()

# ---- report ----
def stats(name, arr):
    a = np.array(arr)
    print(f"  {name:<24s}  mean={a.mean():7.2f}  median={np.median(a):7.2f}  "
          f"p95={np.percentile(a,95):7.2f}  std={a.std():6.2f}  ms")

n = len(t_total)
wall = t_run_end - t_run_start
print("="*72)
print(f"Per-image timing over {n} images (milliseconds):")
stats("1) read (disk)",       t_read)
stats("2) preprocess",        t_pre)
stats("3) forward (GPU)",     t_fwd)
stats("4) postprocess",       t_post)
stats("5) write (disk)",      t_write)
stats("   TOTAL per image",   t_total)
print("="*72)
print(f"  Wall time   : {wall:.2f} s for {n} images  ({n/wall:.2f} img/s)")
print(f"  Mean total  : {np.mean(t_total):.2f} ms/image")
print(f"  GPU forward : {np.mean(t_fwd):.2f} ms/image ({np.mean(t_fwd)/np.mean(t_total)*100:.1f}% of total)")
print("="*72)

# ---- machine-readable dump ----
out_json = os.path.join(args.out_dir, "_benchmark.json")
with open(out_json, "w") as f:
    json.dump({
        "n_images":     n,
        "input_size":   args.input_size,
        "out_size_wh":  args.out_size,
        "wall_seconds": wall,
        "mean_ms": {
            "read":        float(np.mean(t_read)),
            "preprocess":  float(np.mean(t_pre)),
            "forward":     float(np.mean(t_fwd)),
            "postprocess": float(np.mean(t_post)),
            "write":       float(np.mean(t_write)),
            "total":       float(np.mean(t_total)),
        },
        "median_ms": {
            "total": float(np.median(t_total)),
            "forward": float(np.median(t_fwd)),
        },
        "device": str(device),
        "torch_version": torch.__version__,
        "n_params_millions": n_params/1e6,
    }, f, indent=2)
print(f"Saved JSON summary: {out_json}")
