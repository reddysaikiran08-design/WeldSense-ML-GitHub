"""Paths and constants for the image detection branch. Nothing here touches the signal pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_ROOT = PROJECT_ROOT / "data" / "image" / "raw" / "LoHi-WELD" / "weld-dataset"     # never modified
RAW_MANIFEST = PROJECT_ROOT / "data" / "image" / "raw" / "LoHi-WELD" / "raw_manifest_sha256.csv"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "image" / "processed" / "lohi_weld_yolo"
RESULTS_DIR = PROJECT_ROOT / "results" / "image_detection"

RESOLUTION_DIRS = {"high": "high_resolution_welds", "low": "low_resolution_welds"}

# Class ids exactly as in the dataset's YOLO files (create_kfold.py: mdict)
CLASS_NAMES = ["pore", "deposit", "discontinuity", "stain"]
CLASS_IDS = {name: i for i, name in enumerate(CLASS_NAMES)}

SEED = 42
SPLIT_FOLDS = 20                 # StratifiedGroupKFold folds; 3 -> test, 3 -> val, 14 -> train (70/15/15)
TEST_FOLDS = (0, 1, 2)
VAL_FOLDS = (3, 4, 5)

# Annotation validation
JSON_YOLO_TOL = 2e-3             # normalised units
MIN_BOX_PX = 1.0                 # a box must be at least this wide and tall INSIDE the image (pixels)
