"""Inference interface for the trained LoHi-WELD defect detector (used by the dashboard).

The model runs ONCE per image at a low confidence floor (BASE_CONF); a confidence slider then filters the
returned boxes. This equals running the detector at the slider threshold: Ultralytics applies the confidence
filter before class-aware NMS, and NMS only lets a higher-scoring box suppress a lower-scoring one, so boxes
below the threshold can never remove boxes above it (verified in tests/test_image_inference.py). The only
difference would come from the max_det=300 cap, which is never reached on these images.

Uploaded images are processed in memory and never written to disk.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from src.image_detection.config import CLASS_NAMES, RESULTS_DIR

DEFAULT_WEIGHTS = RESULTS_DIR / "runs" / "yolo11s_bf16_full" / "weights" / "best.pt"
TEST_METRICS = RESULTS_DIR / "final_test_evaluation" / "test_metrics.json"
IMGSZ = 800
BASE_CONF = 0.01
DEFAULT_CONF = 0.25          # predeclared operating point used in the test evaluation
MAX_PIXELS = 25_000_000      # refuse absurdly large uploads
CLASS_COLORS = {"pore": (42, 120, 214), "deposit": (235, 104, 52), "discontinuity": (27, 175, 122),
                "stain": (237, 161, 0)}
COLUMNS = ["class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]


class DetectorUnavailable(RuntimeError):
    """Weights or the image-detection dependencies are missing."""


class InvalidImage(ValueError):
    """The input could not be decoded as an image."""


def load_detector(weights: Path = DEFAULT_WEIGHTS):
    weights = Path(weights)
    if not weights.exists():
        raise DetectorUnavailable(f"Trained weights not found: {weights.name}. Train with src.image_detection.train.")
    try:
        from ultralytics import YOLO, settings
    except ImportError as exc:
        raise DetectorUnavailable("PyTorch/Ultralytics are not installed (see requirements-image.txt).") from exc
    settings.update({"sync": False})
    model = YOLO(str(weights))
    names = [model.names[i] for i in sorted(model.names)]
    if names != CLASS_NAMES:
        raise DetectorUnavailable(f"Model classes {names} differ from the expected {CLASS_NAMES}.")
    return model


def read_image(data: bytes | Path | Image.Image) -> Image.Image:
    """Decode an uploaded file / path / PIL image into an RGB image (EXIF orientation applied)."""
    try:
        if isinstance(data, Image.Image):
            im = data
        else:
            im = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data)
            im.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImage("The file is not a readable image.") from exc
    if im.width * im.height > MAX_PIXELS:
        raise InvalidImage(f"Image too large ({im.width} x {im.height} px).")
    return ImageOps.exif_transpose(im).convert("RGB")


def detect(model, image: Image.Image, device=None) -> pd.DataFrame:
    """All detections with confidence >= BASE_CONF, sorted by confidence (pixel coordinates of `image`)."""
    arr = np.asarray(image)[..., ::-1].copy()            # Ultralytics expects BGR for numpy input
    kw = dict(imgsz=IMGSZ, conf=BASE_CONF, verbose=False)
    if device is not None:
        kw["device"] = device
    r = model.predict(arr, **kw)[0]
    b = r.boxes
    if len(b) == 0:
        return pd.DataFrame(columns=COLUMNS)
    cls = b.cls.cpu().numpy().astype(int)
    xyxy = b.xyxy.cpu().numpy()
    df = pd.DataFrame({"class_id": cls, "class_name": [CLASS_NAMES[c] for c in cls],
                       "confidence": b.conf.cpu().numpy().astype(float),
                       "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3]})
    return df.sort_values("confidence", ascending=False).reset_index(drop=True)


def filter_conf(dets: pd.DataFrame, conf: float) -> pd.DataFrame:
    return dets[dets.confidence >= conf].reset_index(drop=True)


def class_counts(dets: pd.DataFrame) -> dict[str, int]:
    return {c: int((dets.class_name == c).sum()) for c in CLASS_NAMES}


def draw(image: Image.Image, dets: pd.DataFrame, gt: pd.DataFrame | None = None, min_width: int = 900) -> Image.Image:
    """Image with predicted boxes (class colours + confidence) and optional ground truth (white).
    Small images are enlarged (nearest neighbour) so the boxes stay readable; coordinates are scaled."""
    s = max(1, int(np.ceil(min_width / image.width))) if image.width < min_width else 1
    im = image.resize((image.width * s, image.height * s), Image.NEAREST) if s > 1 else image.copy()
    d = ImageDraw.Draw(im)
    if gt is not None:
        for g in gt.itertuples():
            d.rectangle([g.x1 * s, g.y1 * s, g.x2 * s, g.y2 * s], outline=(255, 255, 255), width=1)
    for p in dets.itertuples():
        col = CLASS_COLORS[p.class_name]
        box = [p.x1 * s, p.y1 * s, p.x2 * s, p.y2 * s]
        d.rectangle(box, outline=col, width=2)
        label = f"{p.class_name} {p.confidence:.2f}"
        tw = d.textlength(label)
        ty = max(box[1] - 12, 0)
        d.rectangle([box[0], ty, box[0] + tw + 4, ty + 11], fill=col)
        d.text((box[0] + 2, ty), label, fill=(255, 255, 255))
    return im


# Streamlit's st.image bilinear-resamples anything wider than 1460 px (2 x 730, its MAXIMUM_CONTENT_WIDTH) and
# re-encodes it as JPEG (quality 90). Display copies are therefore rendered at most this wide and sent as PNG.
DISPLAY_WIDTH = 1460


def render(image: Image.Image, dets: pd.DataFrame, gt: pd.DataFrame | None = None,
           width: int = DISPLAY_WIDTH) -> Image.Image:
    """Display copy of `image` with predicted boxes (class colours + confidence) and optional ground truth.

    The image is scaled ONCE to the output width (small images: integer nearest-neighbour enlargement, so the
    original pixels stay sharp; otherwise Lanczos), and the boxes and labels are then drawn at the output
    resolution with line width and font size proportional to it, so they stay crisp and readable. Aspect
    ratio is preserved. Pass ``width=image.width`` for a full-resolution copy. Display only: the detections
    themselves are computed on the original image by `detect`.
    """
    w, h = image.size
    if 2 * w <= width:
        s = width // w
        im = image.resize((w * s, h * s), Image.NEAREST)
    elif w != width:
        s = width / w
        im = image.resize((width, max(1, round(h * s))), Image.LANCZOS)
    else:
        s, im = 1, image.copy()
    lw = max(2, round(im.width / 480))
    font = ImageFont.load_default(size=max(12, round(im.width / 75)))
    d = ImageDraw.Draw(im)
    if gt is not None:
        for g in gt.itertuples():
            d.rectangle([g.x1 * s, g.y1 * s, g.x2 * s, g.y2 * s], outline=(255, 255, 255), width=max(1, lw - 1))
    for p in dets.itertuples():
        col = CLASS_COLORS[p.class_name]
        box = [p.x1 * s, p.y1 * s, p.x2 * s, p.y2 * s]
        d.rectangle(box, outline=col, width=lw)
        label = f"{p.class_name} {p.confidence:.2f}"
        l, t, r, b = d.textbbox((0, 0), label, font=font)
        pad = max(2, lw)
        th_, tw = b - t + 2 * pad, r - l + 2 * pad
        x0 = min(max(box[0], 0), max(im.width - tw, 0))
        y0 = box[1] - th_ if box[1] - th_ >= 0 else min(box[3], im.height - th_)   # above the box, else below
        d.rectangle([x0, y0, x0 + tw, y0 + th_], fill=col)
        d.text((x0 + pad - l, y0 + pad - t), label, fill=(255, 255, 255), font=font)
    return im


def to_png(image: Image.Image) -> bytes:
    """Lossless PNG bytes (in memory) for display or download."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def ground_truth(label_path: Path, width: int, height: int) -> pd.DataFrame:
    """YOLO label file -> pixel boxes (for example images from the prepared dataset)."""
    rows = []
    if label_path.exists():
        for ln in label_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                c, xc, yc, w, h = ln.split()
                xc, yc, w, h = float(xc) * width, float(yc) * height, float(w) * width, float(h) * height
                rows.append({"class_id": int(c), "class_name": CLASS_NAMES[int(c)],
                             "x1": xc - w / 2, "y1": yc - h / 2, "x2": xc + w / 2, "y2": yc + h / 2})
    return pd.DataFrame(rows, columns=["class_id", "class_name", "x1", "y1", "x2", "y2"])
