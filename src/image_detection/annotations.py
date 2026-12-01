"""Read and validate the LoHi-WELD annotations (read-only).

Source of truth for training labels: the dataset's own YOLO files (`.yolo`), checked against
  * the ACTUAL image size read from the JPEG (the JSON headers of all low-res `_1` crops have width and
    height swapped, so JSON headers are never used for geometry), and
  * the LabelMe JSON rectangles (same boxes, same order, same class) converted with the actual size.

Corrections (applied only to the derived dataset; raw files are never written):
  * box edges are clipped to the image; clipping of more than 0.5 px is recorded;
  * a box that is narrower or shorter than MIN_BOX_PX inside the image after clipping is EXCLUDED
    and recorded (this removes the one degenerate 1-px `deposit` box on the image edge).
No box is added, re-labelled or moved.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from PIL import Image

from src.image_detection.config import (CLASS_IDS, CLASS_NAMES, JSON_YOLO_TOL, MIN_BOX_PX, RAW_ROOT,
                                        RESOLUTION_DIRS)

ROUND_TOL = 1e-3       # YOLO files store 6 decimals; avoid excluding an exact 1-px box through rounding
TINY_BOX_PX = 2.0      # boxes thinner than this are kept but listed


@dataclass
class Box:
    cls: int
    x1: float          # pixels, clipped to the image
    y1: float
    x2: float
    y2: float

    def yolo(self, w: int, h: int) -> str:
        return (f"{self.cls} {(self.x1 + self.x2) / 2 / w:.6f} {(self.y1 + self.y2) / 2 / h:.6f} "
                f"{(self.x2 - self.x1) / w:.6f} {(self.y2 - self.y1) / h:.6f}")


@dataclass
class ImageRecord:
    resolution: str
    stem: str
    image_path: Path
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)     # corrections / exclusions / warnings


def parse_yolo_text(text: str) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        p = ln.split()
        if len(p) != 5:
            raise ValueError(f"YOLO line must have 5 fields: {ln!r}")
        rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    return rows


def json_boxes(path: Path) -> list[tuple[str, float, float, float, float]]:
    j = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for s in j["shapes"]:
        if s.get("shape_type") != "rectangle" or len(s["points"]) != 2:
            raise ValueError(f"{path.name}: non-rectangle shape")
        (xa, ya), (xb, yb) = s["points"]
        out.append((s["label"], float(min(xa, xb)), float(min(ya, yb)), float(max(xa, xb)), float(max(ya, yb))))
    return out


def validate_image(resolution: str, stem: str, img: Path, yolo_path: Path, json_path: Path) -> ImageRecord:
    with Image.open(img) as im:              # header only: actual size
        w, h = im.size
    rec = ImageRecord(resolution, stem, img, w, h)
    yolo = parse_yolo_text(yolo_path.read_text(encoding="utf-8"))
    jb = json_boxes(json_path)

    def event(kind, k, detail):
        rec.events.append({"resolution": resolution, "stem": stem, "box_index": k, "event": kind, "detail": detail})

    if len(yolo) != len(jb):
        event("count_mismatch", None, f"yolo {len(yolo)} vs json {len(jb)} boxes")
    for k, (cls, xc, yc, bw, bh) in enumerate(yolo):
        if cls not in range(len(CLASS_NAMES)):
            event("excluded_bad_class", k, f"class id {cls}")
            continue
        x1, x2 = (xc - bw / 2) * w, (xc + bw / 2) * w
        y1, y2 = (yc - bh / 2) * h, (yc + bh / 2) * h
        if k < len(jb):
            lab, jx1, jy1, jx2, jy2 = jb[k]
            if CLASS_IDS.get(lab) != cls:
                event("class_mismatch_json", k, f"yolo {CLASS_NAMES[cls]} vs json {lab}")
            diff = max(abs(x1 - jx1) / w, abs(x2 - jx2) / w, abs(y1 - jy1) / h, abs(y2 - jy2) / h)
            if diff > JSON_YOLO_TOL:
                event("geometry_mismatch_json", k, f"max normalised edge difference {diff:.4f}")
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        clipped = max(cx1 - x1, cy1 - y1, x2 - cx2, y2 - cy2)
        bw_in, bh_in = cx2 - cx1, cy2 - cy1
        if bw_in < MIN_BOX_PX - ROUND_TOL or bh_in < MIN_BOX_PX - ROUND_TOL:
            event("excluded_degenerate", k, f"{CLASS_NAMES[cls]} box [{x1:.2f},{y1:.2f},{x2:.2f},{y2:.2f}] px is "
                                            f"{bw_in:.2f} x {bh_in:.2f} px inside the {w}x{h} image")
            continue
        if clipped > 0.5:
            event("clipped_to_image", k, f"{CLASS_NAMES[cls]} edge moved by up to {clipped:.2f} px")
        if min(bw_in, bh_in) < TINY_BOX_PX:
            event("kept_tiny_box", k, f"{CLASS_NAMES[cls]} box {bw_in:.2f} x {bh_in:.2f} px (kept)")
        rec.boxes.append(Box(cls, cx1, cy1, cx2, cy2))
    return rec


def load_records(root: Path = RAW_ROOT) -> list[ImageRecord]:
    """All images of both resolutions with validated, clipped boxes. Raises if an image lacks annotations."""
    recs = []
    for res, d in RESOLUTION_DIRS.items():
        for img in sorted((root / d).glob("*.jpg")):
            yp, jp = img.with_suffix(".yolo"), img.with_suffix(".json")
            if not (yp.exists() and jp.exists()):
                raise FileNotFoundError(f"missing annotation for {img}")
            recs.append(validate_image(res, img.stem, img, yp, jp))
    stems = [r.stem for r in recs]
    if len(stems) != len(set(stems)):
        raise ValueError("image stems are not unique across resolutions")
    return recs


def records_frame(recs: list[ImageRecord]) -> pd.DataFrame:
    rows = []
    for r in recs:
        row = {"resolution": r.resolution, "stem": r.stem, "width": r.width, "height": r.height,
               "n_boxes": len(r.boxes)}
        for i, c in enumerate(CLASS_NAMES):
            row[f"n_{c}"] = sum(b.cls == i for b in r.boxes)
        rows.append(row)
    return pd.DataFrame(rows)


def events_frame(recs: list[ImageRecord]) -> pd.DataFrame:
    ev = [e for r in recs for e in r.events]
    return pd.DataFrame(ev, columns=["resolution", "stem", "box_index", "event", "detail"])
