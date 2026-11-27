"""Data-source declarations for the SSBC 2026 training data.

Edit `DATA_ROOT` (or set `SSBC_DATA_ROOT`) to match your local layout.

Pairing rule:
  For each labeled source, an image in Images/ is labeled iff there is a file
  in Masks/ with the SAME STEM (filename without extension). Extensions don't
  have to match — Images/001.jpg pairs with Masks/001.png. Images without a
  same-stem mask go to the unlabeled pool for the SSL consistency arm.
"""

import os

# ---------------------------------------------------------------------------
# Edit this to point at your top-level data directory.
# ---------------------------------------------------------------------------
DATA_ROOT = os.environ.get("SSBC_DATA_ROOT", "./data")


# ---------------------------------------------------------------------------
# Mixed sources — provide some labeled pairs *and* some unlabeled images.
# ---------------------------------------------------------------------------
LABELED_SOURCES = [
    {
        "name":   "MASD",
        "images": os.path.join(DATA_ROOT, "MASD",    "Images"),
        "masks":  os.path.join(DATA_ROOT, "MASD",    "Masks"),
    },
    {
        "name":   "SBVPI",
        "images": os.path.join(DATA_ROOT, "SBVPI",   "Images"),
        "masks":  os.path.join(DATA_ROOT, "SBVPI",   "Masks"),
    },
    {
        "name":   "SynCROI",
        "images": os.path.join(DATA_ROOT, "SynCROI", "Images"),
        "masks":  os.path.join(DATA_ROOT, "SynCROI", "Masks"),
    },
]


# ---------------------------------------------------------------------------
# Fully unlabeled sources (no Masks/ folder).
# ---------------------------------------------------------------------------
UNLABELED_SOURCES = [
    {
        "name":   "MOBIUS",
        "images": os.path.join(DATA_ROOT, "MOBIUS", "Images"),
    },
]


# ---------------------------------------------------------------------------
# Test datasets — used by predict.py only.
# ---------------------------------------------------------------------------
TEST_DATASETS = ("MOBIUS", "SMD+SLD", "SynMOBIUS")
