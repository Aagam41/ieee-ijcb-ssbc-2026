# Design rationale

This doc maps each cited paper to the module(s) where it shows up in the
code, and explains the deliberate scope choices.

## Paper-to-module map

| Module | Source | What we use |
|---|---|---|---|
| Swin encoder | `timm`, `swin_tiny_patch4_window7_224` | Strides 4/8/16/32, features_only mode. |
| SegMamba GSC+FUE | `models/modules.py` | GSC and FUE modules, ported from 3D to 2D and applied at decoder skip junctions. |
| MuRF (Zou et al., 2026) | `models/murf.py` | Multi-resolution fusion, optional via config. |

## Why this combination

- **Swin-Tiny** is the backbone because it's lightweight, has public
  ImageNet weights via timm, and provides 4-scale features (stride 4–32).
- **SegMamba's GSC + FUE are 2D-portable.** They weight and refine skip
  features by per-pixel uncertainty. Both are single-block additions with
  low parameter cost.
- **MuRF is optional** because it triples encoder forward cost. It's
  in the codebase as an ablation lever — turn it on for a final ablation
  table, not for every training run.

## Why we add a prompt encoder + text encoder

The project brief asks for language prompts, bounding boxes, and
SAM-style positive points. To deliver that we add:

- **SAM prompt encoder** (`models/prompt_encoder.py`) — Kirillov et al.,
  2023. Reusing SAM's prompt encoder rather than rolling our own gives us
  battle-tested positional encoding for box corners and point coordinates.
- **BiomedCLIP text encoder** (`models/text_encoder.py`) — Zhang et al.,
  2023, pretrained on biomedical image–text pairs. Stronger prior on
  ocular terminology than vanilla CLIP.
- **Cross-attention fusion** (`models/fusion.py`) — standard
  multi-head cross-attention block; the contribution is *where* it's
  inserted (configurable per decoder stage), not the block itself.

## Prompt derivation choices

- **Boxes from masks** → tight axis-aligned bbox + 5% padding. Padding
  matters because YOLO will rarely produce a perfectly tight box; we want
  the segmenter to be robust to small box overshoots seen during training.
- **Points from masks** → distance-transform peak per connected component.
  Centroid is unsafe for crescent shapes — the centroid of a crescent
  often falls in its concave region, *outside* the mask. The DT peak is
  always interior.
- **Number of points** → caps at 4 (configurable). On typical eye images
  the sclera splits into 0/1/2 components; the 4-cap accommodates rare
  cases (closed eyelid partly obscuring) without forcing padding.
- **Inference points (no mask available)** → fallback in
  `derive_points_inside_box` places points at 25% / 75% of the box width
  along the box's vertical center line. This is a heuristic — happy to
  replace it with predictions from a small auxiliary network if it
  hurts accuracy.

## Training-time prompt schedule

Training only on GT-derived boxes produces a model that overfits to perfect
boxes and collapses when YOLO is imperfect at test time. We mitigate by
linearly decaying the GT-box probability from 1.0 to 0.0 across the first
`train_yolo_warmup_epochs`. During the decay phase, with probability
`(1 - p_gt)` we perturb the GT box by ~10% to simulate detection error,
and re-derive points inside the perturbed box.

This is a budget choice: running a real YOLO inside the training loop
would be more accurate but far slower. If you have spare compute, swap
the perturbation for an actual YOLO forward pass and you'll close any
sim-real gap.

## Loss weighting

Default is 1.0 Dice + 1.0 BCE + 0.5 Boundary. The boundary weight is
deliberately less than 1.0 because the distance-transform map can have
a large dynamic range and over-weighting it can suppress correct interior
predictions. If your validation IoU plateaus and the failures are mostly
boundary noise, raise the boundary weight to 0.75–1.0. If interior holes
appear, lower it.

## Things deliberately left out

- **Test-time augmentation** (h-flip ensembling, multi-scale TTA). Easy
  to add at inference time; would likely buy 0.3–0.5 points of IoU.
- **Pseudo-labelling on SYNCROI**. SYNCROI is synthetic, so its boxes
  are perfect — using it for the first half of YOLO training and real
  data for the second half might help, but adds another moving part.
- **Iris/pupil prompts**. SBVPI provides iris and pupil masks; using
  these as additional negative-region context for the sclera prompt
  could help, but isn't in scope for the v1 design.
