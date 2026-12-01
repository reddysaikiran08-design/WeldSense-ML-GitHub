"""Read-only audit of the LoHi-WELD weld-bead image dataset (no model training).

Inspects the extracted files under data/image/raw/LoHi-WELD/weld-dataset/ and writes
results/image_dataset_audit/:
    dataset_summary.json, class_distribution.csv, image_inventory.csv, duplicate_report.csv,
    split_leakage.csv, class_distribution.png, resolution_distribution.png, sample_grid.png,
    class_samples.png

What is checked (every number comes from the files themselves):
  * images: decodable (PIL verify + full load), format, colour mode, width x height, file size, SHA-256
  * annotations: LabelMe JSON rectangles (label, box geometry, stated vs actual image size) and the
    YOLO .yolo copy (class id, normalised box), and whether the two agree
  * classes: boxes per class and images containing each class (image-level presence is derived
    from the boxes, never invented)
  * duplicates: exact (SHA-256) and potential near-duplicates (64-bit difference hash + mean
    absolute pixel difference; heuristics, reported as candidates)
  * official k-fold/test splits: copies identical to the source files, disjointness, coverage, and
    leakage of acquisitions (low-resolution crops sharing one acquisition id) or near-duplicates
    across split boundaries

Nothing in the dataset folder is modified and no file from it is executed (the archive's .sh/.py
files are only listed; YOLO .cache files are not unpickled).

Usage (from the project root):
    python scripts/audit_image_dataset.py
    python scripts/audit_image_dataset.py --root <weld-dataset dir> --out <dir>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = PROJECT_ROOT / "data" / "image" / "raw" / "LoHi-WELD" / "weld-dataset"
DEFAULT_OUT = PROJECT_ROOT / "results" / "image_dataset_audit"
SOURCE_JSON = "SOURCE.json"                         # provenance record next to weld-dataset/

RESOLUTION_DIRS = {"high": "high_resolution_welds", "low": "low_resolution_welds"}
KFOLD_DIRS = {"high": "kfold_high", "low": "kfold_low"}
# class-id order used by the dataset's own create_kfold.py (mdict) for the YOLO files
CLASS_NAMES = ["pore", "deposit", "discontinuity", "stain"]
CLASS_IDS = {c: i for i, c in enumerate(CLASS_NAMES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LOW_NAME = re.compile(r"^(?P<date>\d{6})_(?P<time>\d{6})_(?P<counter>\d{10})_(?P<cam>CAM\d+)_(?P<flag>[A-Z]+)_(?P<crop>\d+)$")
YOLO_TOL = 2e-3                                     # tolerance between JSON box and YOLO box (normalised units)
NEAR_DHASH_MAX = 4                                  # candidate if dHash Hamming distance <= this ...
NEAR_MAD_MAX = 10.0                                 # ... and mean |pixel diff| on 64x64 grey <= this (0-255)
SEED = 42

# reference categorical palette, slots 1-4 in fixed order (classes); slots 1-2 for resolution groups
CLASS_COLORS = {"pore": "#2a78d6", "deposit": "#eb6834", "discontinuity": "#1baf7a", "stain": "#eda100"}
GROUP_COLORS = {"high": "#2a78d6", "low": "#eb6834"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


# --------------------------------------------------------------------------- per-file checks
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_info(path: Path) -> dict:
    """Decode an image fully. Never raises: problems are returned in 'error'."""
    info = {"format": None, "mode": None, "width": None, "height": None, "decodable": False,
            "exif_orientation": None, "rgb_channels_identical": None, "error": ""}
    try:
        with Image.open(path) as im:
            im.verify()                               # structural check
        with Image.open(path) as im:                  # verify() invalidates the object; reopen and decode
            im.load()
            info.update(format=im.format, mode=im.mode, width=im.width, height=im.height, decodable=True,
                        exif_orientation=im.getexif().get(0x0112))
            if im.mode == "RGB":
                a = np.asarray(im)
                # JPEG chroma rounding can leave +-1 differences in grey images; treat <= 2 as identical
                info["rgb_channels_identical"] = bool(max(np.abs(a[..., 0].astype(int) - a[..., 1]).max(),
                                                          np.abs(a[..., 0].astype(int) - a[..., 2]).max()) <= 2)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return info


def parse_labelme(path: Path) -> tuple[dict | None, list[dict], list[str]]:
    """Return (header, boxes, problems). Boxes: label, x1, y1, x2, y2 (pixels, x1<x2, y1<y2)."""
    problems: list[str] = []
    try:
        j = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [], [f"json unreadable: {type(exc).__name__}"]
    boxes = []
    for s in j.get("shapes", []):
        label, pts = s.get("label"), s.get("points") or []
        if s.get("shape_type") != "rectangle":
            problems.append(f"shape_type {s.get('shape_type')}")
            continue
        if len(pts) != 2:
            problems.append("rectangle without 2 points")
            continue
        (xa, ya), (xb, yb) = pts
        boxes.append({"label": label, "x1": float(min(xa, xb)), "y1": float(min(ya, yb)),
                      "x2": float(max(xa, xb)), "y2": float(max(ya, yb))})
    header = {"imageWidth": j.get("imageWidth"), "imageHeight": j.get("imageHeight"),
              "imagePath": j.get("imagePath"), "version": j.get("version")}
    return header, boxes, problems


def box_problems(boxes: list[dict], width: int, height: int) -> collections.Counter:
    c = collections.Counter()
    for b in boxes:
        if b["label"] not in CLASS_IDS:
            c["unknown label"] += 1
        if b["x2"] - b["x1"] <= 0 or b["y2"] - b["y1"] <= 0:
            c["zero-area box"] += 1
        if b["x1"] < 0 or b["y1"] < 0 or b["x2"] > width or b["y2"] > height:
            c["box outside image"] += 1
    return c


def parse_yolo(path: Path) -> tuple[list[tuple], list[str]]:
    rows, problems = [], []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return [], [f"yolo unreadable: {type(exc).__name__}"]
    for ln in lines:
        if not ln.strip():
            continue
        parts = ln.split()
        try:
            cls, xc, yc, w, h = int(parts[0]), *map(float, parts[1:5])
        except (ValueError, IndexError):
            problems.append("malformed yolo line")
            continue
        if len(parts) != 5:
            problems.append("yolo line without 5 fields")
        if cls not in range(len(CLASS_NAMES)):
            problems.append("yolo class id out of range")
        if not all(0 <= v <= 1 for v in (xc, yc, w, h)):
            problems.append("yolo coordinate outside [0, 1]")
        rows.append((cls, xc, yc, w, h))
    return rows, problems


def yolo_matches_json(boxes: list[dict], yolo: list[tuple], width: int, height: int, tol: float = YOLO_TOL) -> bool:
    """Same boxes in the same order: class id and normalised centre/size within `tol`."""
    if len(boxes) != len(yolo):
        return False
    for b, (cls, xc, yc, w, h) in zip(boxes, yolo):
        if CLASS_IDS.get(b["label"]) != cls:
            return False
        exp = ((b["x1"] + b["x2"]) / 2 / width, (b["y1"] + b["y2"]) / 2 / height,
               (b["x2"] - b["x1"]) / width, (b["y2"] - b["y1"]) / height)
        if max(abs(a - e) for a, e in zip((xc, yc, w, h), exp)) > tol:
            return False
    return True


def group_key(stem: str, resolution: str) -> tuple[str, str]:
    """(group id, how it was derived). Low-res: acquisition id from the file name (date_time_counter_cam,
    without the crop index); high-res: numeric prefix before '_' (meaning undocumented)."""
    if resolution == "low":
        m = LOW_NAME.match(stem)
        if m:
            return f"{m['date']}_{m['time']}_{m['counter']}_{m['cam']}", "acquisition id from file name"
        return stem, "unparsed name (own group)"
    return f"prefix {stem.split('_')[0]}", "numeric prefix (undocumented meaning)"


def low_name_fields(stem: str) -> dict:
    m = LOW_NAME.match(stem)
    return {"date": m["date"], "flag": m["flag"], "crop": int(m["crop"])} if m else {}


# --------------------------------------------------------------------------- hashing
def grey_array(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)


def dhash(path: Path, size: int = 8) -> int:
    """64-bit horizontal difference hash (implemented with PIL + NumPy; no extra dependency)."""
    a = grey_array(path, (size + 1, size))
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int(np.packbits(bits).view(">u8")[0])


def hamming_matrix_row(h: np.ndarray, i: int) -> np.ndarray:
    return np.bitwise_count(np.bitwise_xor(h[i], h[i + 1:]))


def near_duplicate_candidates(paths: list[Path], hashes: np.ndarray, max_dist: int = NEAR_DHASH_MAX,
                              max_mad: float | None = NEAR_MAD_MAX) -> list[tuple[int, int, int, float]]:
    """(i, j, dhash distance, mean abs grey difference at 64x64) for pairs with dHash distance <= max_dist
    and (unless max_mad is None) pixel difference <= max_mad."""
    out, cache = [], {}

    def small(k):
        if k not in cache:
            cache[k] = grey_array(paths[k], (64, 64))
        return cache[k]

    for i in range(len(hashes) - 1):
        d = hamming_matrix_row(hashes, i)
        for off in np.flatnonzero(d <= max_dist):
            j = i + 1 + int(off)
            mad = float(np.abs(small(i) - small(j)).mean())
            if max_mad is None or mad <= max_mad:
                out.append((i, j, int(d[off]), mad))
    return out


# --------------------------------------------------------------------------- inventory
def inventory(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One row per source image; one row per box. Plus counts of other files."""
    rows, box_rows = [], []
    other = collections.Counter()
    for res, dname in RESOLUTION_DIRS.items():
        d = root / dname
        if not d.is_dir():
            raise FileNotFoundError(f"missing folder {d}")
        files = sorted(d.iterdir())
        stems = collections.defaultdict(dict)
        for p in files:
            stems[p.stem][p.suffix.lower()] = p
        for stem, by_ext in sorted(stems.items()):
            img = next((by_ext[e] for e in by_ext if e in IMAGE_EXTS), None)
            for e in by_ext:
                if e not in IMAGE_EXTS | {".json", ".yolo"}:
                    other[f"{dname}/*{e}"] += 1
            if img is None:
                rows.append({"resolution": res, "stem": stem, "file": None, "problems": "annotation without image"})
                continue
            info = image_info(img)
            problems = [info["error"]] if info["error"] else []
            r = {"resolution": res, "stem": stem, "file": str(img.relative_to(root)).replace("\\", "/"),
                 "bytes": img.stat().st_size, "sha256": sha256(img), **info,
                 "has_json": ".json" in by_ext, "has_yolo": ".yolo" in by_ext}
            g, how = group_key(stem, res)
            r.update(group=g, group_rule=how, **{f"name_{k}": v for k, v in low_name_fields(stem).items()})
            boxes, yolo = [], []
            if ".json" in by_ext:
                header, boxes, jp = parse_labelme(by_ext[".json"])
                problems += jp
                if header and info["decodable"]:
                    if (header["imageWidth"], header["imageHeight"]) != (info["width"], info["height"]):
                        problems.append("json image size differs from actual")
                    if header["imagePath"] not in (stem, img.name):
                        problems.append("json imagePath differs from file name")
                    bp = box_problems(boxes, info["width"], info["height"])
                    problems += [f"{k} x{v}" for k, v in bp.items()]
            else:
                problems.append("missing json annotation")
            if ".yolo" in by_ext:
                yolo, yp = parse_yolo(by_ext[".yolo"])
                problems += sorted(set(yp))
                r["yolo_matches_json"] = bool(info["decodable"] and yolo_matches_json(boxes, yolo, info["width"], info["height"]))
            else:
                problems.append("missing yolo annotation")
                r["yolo_matches_json"] = False
            annotated = ".json" in by_ext                 # without a JSON file the box count is unknown, not 0
            r["n_boxes"] = len(boxes) if annotated else np.nan
            for c in CLASS_NAMES:
                r[f"n_{c}"] = sum(b["label"] == c for b in boxes) if annotated else np.nan
            r["problems"] = "; ".join(problems)
            rows.append(r)
            for b in boxes:
                w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
                box_rows.append({"resolution": res, "stem": stem, "label": b["label"], "x1": b["x1"], "y1": b["y1"],
                                 "x2": b["x2"], "y2": b["y2"], "box_w": w, "box_h": h,
                                 "rel_area": (w * h) / (info["width"] * info["height"]) if info["decodable"] else np.nan})
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.parent.name not in RESOLUTION_DIRS.values() and "images" not in p.parts \
                and "labels" not in p.parts:
            other[str(p.relative_to(root)).replace("\\", "/")] += 1
    return pd.DataFrame(rows), pd.DataFrame(box_rows), dict(other)


# --------------------------------------------------------------------------- splits
def read_splits(root: Path, inv: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Parse kfold_*/ (test + fold0..4 train/val) and check the copies against the source files."""
    src = inv.set_index(["resolution", "stem"])
    rows, checks = [], {}
    for res, kdir in KFOLD_DIRS.items():
        base = root / kdir
        if not base.is_dir():
            checks[res] = {"present": False}
            continue
        parts = [("test", None, base / "test")] + [
            (sub, k, base / f"fold{k}" / sub) for k in range(5) for sub in ("train", "val")]
        copy_mismatch = label_mismatch = missing_src = 0
        for name, k, d in parts:
            for img in sorted((d / "images").glob("*")):
                stem = img.stem
                rows.append({"resolution": res, "split": name, "fold": k, "stem": stem})
                if (res, stem) not in src.index:
                    missing_src += 1
                    continue
                s = src.loc[(res, stem)]
                if sha256(img) != s.sha256:
                    copy_mismatch += 1
                lab = d / "labels" / f"{stem}.txt"
                yolo_src = root / RESOLUTION_DIRS[res] / f"{stem}.yolo"
                if not lab.exists() or not yolo_src.exists() or lab.read_bytes() != yolo_src.read_bytes():
                    label_mismatch += 1
        checks[res] = {"present": True, "copies_differing_from_source": copy_mismatch,
                       "labels_differing_from_source_yolo": label_mismatch, "split_images_without_source": missing_src}
    return pd.DataFrame(rows), checks


def split_checks(splits: pd.DataFrame, inv: pd.DataFrame) -> dict:
    """Disjointness, coverage and group leakage for each resolution's official split."""
    out = {}
    for res, g in splits.groupby("resolution"):
        all_stems = set(inv.loc[inv.resolution == res, "stem"])
        test = set(g.loc[g.split == "test", "stem"])
        vals = {k: set(g.loc[(g.split == "val") & (g.fold == k), "stem"]) for k in range(5)}
        trains = {k: set(g.loc[(g.split == "train") & (g.fold == k), "stem"]) for k in range(5)}
        trainval = set().union(*vals.values())
        val_overlap = sum(len(vals[a] & vals[b]) for a in range(5) for b in range(a + 1, 5))
        groups = inv[inv.resolution == res].set_index("stem").group
        test_groups = {groups[s] for s in test}
        tv_groups = {groups[s] for s in trainval}
        shared = test_groups & tv_groups
        fold_leak = []
        for k in range(5):
            gv = {groups[s] for s in vals[k]}
            gt = {groups[s] for s in trains[k]}
            fold_leak.append(len(gv & gt))
        out[res] = {
            "test_images": len(test), "trainval_images": len(trainval),
            "fold_sizes": {f"fold{k}": {"train": len(trains[k]), "val": len(vals[k])} for k in range(5)},
            "test_trainval_overlap_images": len(test & trainval),
            "val_folds_pairwise_overlap_images": val_overlap,
            "train_val_overlap_images_per_fold": [len(trains[k] & vals[k]) for k in range(5)],
            "train_equals_trainval_minus_val": all(trains[k] == trainval - vals[k] for k in range(5)),
            "images_in_no_split": len(all_stems - test - trainval),
            "group_rule": inv.loc[inv.resolution == res, "group_rule"].iloc[0],
            "groups_total": int(groups.nunique()),
            "groups_in_test": len(test_groups), "groups_in_trainval": len(tv_groups),
            "groups_shared_test_and_trainval": len(shared),
            "test_images_whose_group_is_also_in_trainval": int(sum(groups[s] in shared for s in test)),
            "groups_shared_train_and_val_per_fold": fold_leak,
        }
    return out


def split_of(splits: pd.DataFrame) -> dict:
    """(resolution, stem) -> 'test' or 'val_fold{k}' (trainval images are in exactly one val fold)."""
    m = {}
    for r in splits.itertuples():
        if r.split == "test":
            m[(r.resolution, r.stem)] = "test"
        elif r.split == "val":
            m[(r.resolution, r.stem)] = f"val_fold{int(r.fold)}"
    return m


# --------------------------------------------------------------------------- duplicates
def duplicate_report(root: Path, inv: pd.DataFrame, splits_map: dict) -> pd.DataFrame:
    ok = inv[inv.decodable.fillna(False).astype(bool)].reset_index(drop=True)
    rows = []
    for _, g in ok.groupby("sha256"):
        if len(g) > 1:
            g = g.sort_values(["resolution", "stem"])
            a = g.iloc[0]
            for _, b in g.iloc[1:].iterrows():
                rows.append(("exact", a, b, 0, 0.0))
    paths = [root / f for f in ok.file]
    hashes = np.array([dhash(p) for p in paths], dtype=np.uint64)
    # every dHash-similar pair is listed so the decision can be checked; only pairs whose pixels are also
    # close are near-duplicate candidates (dHash alone over-flags weld beads, which share one geometry)
    for i, j, d, mad in near_duplicate_candidates(paths, hashes, max_mad=None):
        a, b = ok.iloc[i], ok.iloc[j]
        if a.sha256 == b.sha256:
            continue
        rows.append(("near (candidate)" if mad <= NEAR_MAD_MAX else "dHash-similar only (pixels differ)", a, b, d, mad))
    out = []
    for kind, a, b, d, mad in rows:
        sa, sb = splits_map.get((a.resolution, a.stem), "none"), splits_map.get((b.resolution, b.stem), "none")
        out.append({"type": kind, "resolution_a": a.resolution, "file_a": a.file, "resolution_b": b.resolution,
                    "file_b": b.file, "dhash_distance": d, "mean_abs_grey_diff_64px": round(mad, 3),
                    "same_group": a.group == b.group and a.resolution == b.resolution,
                    "split_a": sa, "split_b": sb,
                    "crosses_test_trainval": a.resolution == b.resolution and (sa == "test") != (sb == "test")
                                             and "none" not in (sa, sb),
                    "same_boxes": bool(a.n_boxes == b.n_boxes and all(a[f"n_{c}"] == b[f"n_{c}"] for c in CLASS_NAMES))})
    cols = ["type", "resolution_a", "file_a", "resolution_b", "file_b", "dhash_distance", "mean_abs_grey_diff_64px",
            "same_group", "split_a", "split_b", "crosses_test_trainval", "same_boxes"]
    return pd.DataFrame(out, columns=cols)


# --------------------------------------------------------------------------- tables
def class_distribution(inv: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for res in ["high", "low", "all"]:
        im = inv if res == "all" else inv[inv.resolution == res]
        bx = boxes if res == "all" else boxes[boxes.resolution == res]
        n_img, n_box = len(im), len(bx)
        for c in CLASS_NAMES:
            nb = int((bx.label == c).sum())
            ni = int((im[f"n_{c}"] > 0).sum())
            only = int(((im[f"n_{c}"] > 0) & (im.n_boxes == im[f"n_{c}"])).sum())
            rows.append({"resolution": res, "class": c, "boxes": nb, "share_of_boxes": nb / n_box if n_box else np.nan,
                         "images_containing_class": ni, "share_of_images": ni / n_img if n_img else np.nan,
                         "images_with_only_this_class": only})
        rows.append({"resolution": res, "class": "(no boxes)", "boxes": 0, "share_of_boxes": np.nan,
                     "images_containing_class": int((im.n_boxes == 0).sum()),
                     "share_of_images": float((im.n_boxes == 0).mean()) if n_img else np.nan,
                     "images_with_only_this_class": int((im.n_boxes == 0).sum())})
    return pd.DataFrame(rows)


def split_class_table(inv: pd.DataFrame, splits_map: dict) -> pd.DataFrame:
    d = inv.assign(split=[("test" if splits_map.get((r, s)) == "test" else "trainval" if (r, s) in splits_map else "none")
                          for r, s in zip(inv.resolution, inv.stem)])
    t = d.groupby(["resolution", "split"]).agg(images=("stem", "size"), **{f"boxes_{c}": (f"n_{c}", "sum")
                                                                            for c in CLASS_NAMES})
    return t.reset_index()


def describe(x: pd.Series) -> dict:
    x = x.dropna()
    if x.empty:
        return {}
    q = x.quantile([0.0, 0.1, 0.5, 0.9, 1.0])
    return {"min": float(q[0.0]), "p10": float(q[0.1]), "median": float(q[0.5]), "p90": float(q[0.9]),
            "max": float(q[1.0]), "mean": float(x.mean())}


# --------------------------------------------------------------------------- figures
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "axes.titlecolor": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def plot_class_distribution(cd: pd.DataFrame, path: Path) -> None:
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(CLASS_NAMES))
    for ax, col, title in [(axes[0], "boxes", "Annotated boxes per class"),
                           (axes[1], "images_containing_class", "Images containing at least one box of the class")]:
        for k, res in enumerate(["high", "low"]):
            v = cd[(cd.resolution == res) & cd["class"].isin(CLASS_NAMES)].set_index("class").loc[CLASS_NAMES, col]
            bars = ax.bar(x + (k - 0.5) * 0.38, v.to_numpy(), 0.36, color=GROUP_COLORS[res], edgecolor=SURFACE,
                          linewidth=2, label=f"{res}-resolution images")
            ax.bar_label(bars, labels=[f"{int(n):,}" for n in v], fontsize=8, color=INK_2, padding=2)
        ax.set_xticks(x, CLASS_NAMES)
        ax.set_title(title, loc="left", fontsize=11)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Boxes")
    axes[1].set_ylabel("Images")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("LoHi-WELD class distribution (from the JSON bounding-box annotations)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_resolution_distribution(inv: pd.DataFrame, path: Path) -> None:
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, res in zip(axes, ["high", "low"]):
        d = inv[(inv.resolution == res) & inv.decodable.astype(bool)]
        cnt = d.groupby(["width", "height"]).size().reset_index(name="n")
        ax.scatter(cnt.width, cnt.height, s=12 + 4 * np.sqrt(cnt.n), color=GROUP_COLORS[res], alpha=0.6,
                   edgecolors=SURFACE, linewidths=0.8)
        ax.set_title(f"{res}-resolution images (n = {len(d):,}; {len(cnt):,} distinct sizes)", loc="left", fontsize=11)
        ax.set_xlabel("Width (px)")
        ax.set_ylabel("Height (px)")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Image dimensions (marker area grows with the number of images of that exact size)", x=0.01,
                 ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _draw(root: Path, row, boxes: pd.DataFrame, highlight: str | None = None, scale: int = 1) -> Image.Image:
    with Image.open(root / row.file) as im:
        im = im.convert("RGB")
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)
    dr = ImageDraw.Draw(im)
    for b in boxes[(boxes.resolution == row.resolution) & (boxes.stem == row.stem)].itertuples():
        if highlight and b.label != highlight:
            continue
        dr.rectangle([b.x1 * scale, b.y1 * scale, b.x2 * scale, b.y2 * scale], outline=CLASS_COLORS.get(b.label, "#ffffff"),
                     width=max(1, scale))
    return im


def plot_sample_grid(root: Path, inv: pd.DataFrame, boxes: pd.DataFrame, path: Path, n_high: int = 6,
                     n_low: int = 12) -> None:
    plt = _mpl()
    from matplotlib.patches import Patch
    rng = np.random.default_rng(SEED)
    ok = inv[inv.decodable.astype(bool)]
    hi = ok[ok.resolution == "high"].iloc[np.sort(rng.choice((ok.resolution == "high").sum(), n_high, replace=False))]
    lo = ok[ok.resolution == "low"].iloc[np.sort(rng.choice((ok.resolution == "low").sum(), n_low, replace=False))]
    cols_low = n_low // 2
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 0.75], hspace=0.12)
    top = gs[0].subgridspec(3, 2, hspace=0.35, wspace=0.05)
    bot = gs[1].subgridspec(2, cols_low, hspace=0.45, wspace=0.08)
    for k, row in enumerate(hi.itertuples()):
        ax = fig.add_subplot(top[k // 2, k % 2])
        ax.imshow(_draw(root, row, boxes))
        ax.set_title(f"{row.stem}  ({row.width}×{row.height}, {row.n_boxes} boxes)", fontsize=8, color=INK_2, loc="left")
        ax.axis("off")
    for k, row in enumerate(lo.itertuples()):
        ax = fig.add_subplot(bot[k // cols_low, k % cols_low])
        ax.imshow(_draw(root, row, boxes, scale=4))
        ax.set_title(f"{row.width}×{row.height} px · {row.n_boxes} boxes", fontsize=7, color=INK_2)
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor="none", edgecolor=CLASS_COLORS[c], linewidth=2, label=c) for c in CLASS_NAMES],
               loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"Random samples (seed {SEED}): {n_high} high-resolution (top) and {n_low} low-resolution (bottom, "
                 "shown enlarged) images with their annotated boxes", x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_class_samples(root: Path, inv: pd.DataFrame, boxes: pd.DataFrame, path: Path, per_group: int = 3) -> None:
    """Per class: images containing the class (most boxes of that class first), only that class's boxes drawn."""
    plt = _mpl()
    ok = inv[inv.decodable.astype(bool)]
    fig, axes = plt.subplots(len(CLASS_NAMES), 2 * per_group, figsize=(15, 9),
                             gridspec_kw={"width_ratios": [3] * per_group + [1] * per_group})
    for r, c in enumerate(CLASS_NAMES):
        for g, res in enumerate(["high", "low"]):
            cand = ok[(ok.resolution == res) & (ok[f"n_{c}"] > 0)]
            cand = cand.assign(share=cand[f"n_{c}"] / cand.n_boxes).sort_values(["share", f"n_{c}", "stem"],
                                                                                 ascending=[False, False, True])
            for k in range(per_group):
                ax = axes[r, g * per_group + k]
                ax.axis("off")
                if k < len(cand):
                    row = cand.iloc[k]
                    ax.imshow(_draw(root, row, boxes, highlight=c, scale=1 if res == "high" else 4))
                    ax.set_title(f"{res} · {int(row[f'n_{c}'])} {c}", fontsize=7, color=INK_2)
        axes[r, 0].text(-0.02, 0.5, c, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=11,
                        color=CLASS_COLORS[c], fontweight="bold")
    fig.suptitle("Representative images per class (images where the class has the largest share of boxes; "
                 "only that class's boxes drawn)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main
@dataclass
class AuditResult:
    summary: dict
    inventory: pd.DataFrame
    boxes: pd.DataFrame
    class_distribution: pd.DataFrame
    duplicates: pd.DataFrame
    splits: pd.DataFrame = field(default_factory=pd.DataFrame)


def audit(root: Path = DEFAULT_ROOT, out: Path | None = DEFAULT_OUT, figures: bool = True,
          verbose: bool = True) -> AuditResult:
    t0 = time.time()
    root = Path(root)
    log = print if verbose else (lambda *a, **k: None)
    inv, boxes, other_files = inventory(root)
    log(f"inventory: {len(inv)} images, {len(boxes)} boxes ({time.time() - t0:.1f}s)")
    splits, copy_checks = read_splits(root, inv)
    smap = split_of(splits) if len(splits) else {}
    sc = split_checks(splits, inv) if len(splits) else {}
    log(f"splits parsed ({time.time() - t0:.1f}s)")
    dup = duplicate_report(root, inv, smap)
    log(f"duplicates: {(dup.type == 'exact').sum()} exact, {(dup.type == 'near (candidate)').sum()} near candidates, "
        f"{(dup.type == 'dHash-similar only (pixels differ)').sum()} dHash-similar pairs rejected ({time.time() - t0:.1f}s)")
    cd = class_distribution(inv, boxes)
    sct = split_class_table(inv, smap)

    dec = inv.decodable.fillna(False).astype(bool)
    by_res = {}
    for res in ["high", "low"]:
        d = inv[inv.resolution == res]
        b = boxes[boxes.resolution == res]
        nb = b.label.value_counts().reindex(CLASS_NAMES, fill_value=0)
        by_res[res] = {
            "images": int(len(d)), "boxes": int(len(b)),
            "width_px": describe(d.width.astype(float)), "height_px": describe(d.height.astype(float)),
            "distinct_sizes": int(d.groupby(["width", "height"]).ngroups),
            "file_bytes": describe(d.bytes.astype(float)),
            "boxes_per_image": describe(d.n_boxes.astype(float)),
            "images_without_boxes": int((d.n_boxes == 0).sum()),
            "boxes_per_class": {c: int(nb[c]) for c in CLASS_NAMES},
            "box_imbalance_ratio_max_over_min": float(nb.max() / nb.min()) if nb.min() else None,
            "distinct_classes_per_image": {str(k): int(v) for k, v in
                                           (d[[f"n_{c}" for c in CLASS_NAMES]] > 0).sum(axis=1).value_counts().sort_index().items()},
            "box_width_px_by_class": {c: describe(b.loc[b.label == c, "box_w"]) for c in CLASS_NAMES},
            "box_height_px_by_class": {c: describe(b.loc[b.label == c, "box_h"]) for c in CLASS_NAMES},
            "box_relative_area_by_class": {c: describe(b.loc[b.label == c, "rel_area"]) for c in CLASS_NAMES},
            "groups": {"rule": d.group_rule.iloc[0] if len(d) else None, "n_groups": int(d.group.nunique()),
                       "images_per_group": {str(k): int(v) for k, v in d.group.value_counts().value_counts().sort_index().items()}},
        }
        if res == "low" and "name_flag" in d:
            ct = pd.crosstab(d.name_flag, d.n_boxes > 0)
            by_res[res]["file_name_flag_vs_has_boxes"] = {
                str(f): {"with_boxes": int(ct.loc[f].get(True, 0)), "without_boxes": int(ct.loc[f].get(False, 0))}
                for f in ct.index}
            by_res[res]["file_name_flag_constant_within_acquisition"] = bool((d.groupby("group").name_flag.nunique() == 1).all())
            by_res[res]["acquisition_dates"] = {str(k): int(v) for k, v in d.name_date.value_counts().sort_index().items()}
        if res == "high":
            by_res[res]["name_prefix_counts"] = {str(k): int(v) for k, v in d.group.value_counts().sort_index().items()}

    prov = {}
    sp = root.parent / SOURCE_JSON
    if sp.exists():
        prov = json.loads(sp.read_text(encoding="utf-8"))
        arc = root.parent / prov.get("archive_file", "")
        if arc.is_file():
            prov["archive_sha256_verified_now"] = sha256(arc).upper() == prov.get("archive_sha256", "").upper()

    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_root": str(root.relative_to(PROJECT_ROOT)) if root.is_relative_to(PROJECT_ROOT) else str(root),
        "provenance": prov,
        "totals": {"images": int(len(inv)), "boxes": int(len(boxes)),
                   "decodable_images": int(dec.sum()), "undecodable_images": int((~dec).sum()),
                   "images_with_problems": int((inv.problems.fillna("") != "").sum()),
                   "missing_json": int((~inv.has_json.fillna(False).astype(bool)).sum()),
                   "missing_yolo": int((~inv.has_yolo.fillna(False).astype(bool)).sum()),
                   "yolo_disagrees_with_json": int((~inv.yolo_matches_json.fillna(False).astype(bool)).sum()),
                   "formats": {str(k): int(v) for k, v in inv.format.value_counts().items()},
                   "colour_modes": {str(k): int(v) for k, v in inv["mode"].value_counts().items()},
                   "rgb_images_with_identical_channels": int(inv.rgb_channels_identical.fillna(False).astype(bool).sum()),
                   "images_with_exif_orientation_tag": int(inv.exif_orientation.notna().sum()),
                   "file_extensions": {str(k): int(v) for k, v in inv.file.str.extract(r"(\.[^.]+)$")[0].str.lower()
                                       .value_counts().items()},
                   "boxes_per_class": {c: int((boxes.label == c).sum()) for c in CLASS_NAMES},
                   "labels_found": sorted(boxes.label.unique().tolist()),
                   "annotation_shape_types": ["rectangle"] if len(boxes) else []},
        "problem_counts": dict(collections.Counter(p for ps in inv.problems.fillna("") for p in ps.split("; ") if p)),
        "by_resolution": by_res,
        "duplicates": {"exact_pairs": int((dup.type == "exact").sum()),
                       "exact_pairs_cross_resolution": int(((dup.type == "exact") & (dup.resolution_a != dup.resolution_b)).sum()),
                       "near_candidate_pairs": int((dup.type == "near (candidate)").sum()),
                       "near_candidates_same_group": int(((dup.type == "near (candidate)") & dup.same_group).sum()),
                       "dhash_similar_pairs_rejected_pixels_differ": int((dup.type == "dHash-similar only (pixels differ)").sum()),
                       "min_pixel_difference_of_rejected_pairs": float(dup.loc[dup.type == "dHash-similar only (pixels differ)",
                                                                              "mean_abs_grey_diff_64px"].min())
                       if (dup.type == "dHash-similar only (pixels differ)").any() else None,
                       "duplicate_or_candidate_pairs_crossing_official_test_trainval":
                           int((dup.crosses_test_trainval & (dup.type != "dHash-similar only (pixels differ)")).sum()),
                       "method": f"exact = identical SHA-256; near candidate = dHash(64-bit) Hamming distance <= "
                                 f"{NEAR_DHASH_MAX} and mean |grey difference| at 64x64 <= {NEAR_MAD_MAX} (heuristic)"},
        "official_splits": {"copies_vs_source": copy_checks, "checks": sc,
                            "method_from_create_kfold_py": "image-level random split: train_test_split(test_size=0.2, "
                                                           "random_state=1), then KFold(5, shuffle=True, random_state=100) "
                                                           "on the remaining images; no grouping"},
        "other_files": other_files,
        "runtime_s": round(time.time() - t0, 1),
    }
    res = AuditResult(summary, inv, boxes, cd, dup, splits)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        cd.to_csv(out / "class_distribution.csv", index=False, float_format="%.6f")
        inv.drop(columns=["group_rule"]).to_csv(out / "image_inventory.csv", index=False)
        dup.to_csv(out / "duplicate_report.csv", index=False)
        sct.to_csv(out / "split_class_distribution.csv", index=False)
        leak = []
        for r, chk in sc.items():
            leak.append({"resolution": r, **{k: v for k, v in chk.items() if not isinstance(v, (dict, list))},
                         "groups_shared_train_and_val_per_fold": " ".join(map(str, chk["groups_shared_train_and_val_per_fold"]))})
        pd.DataFrame(leak).to_csv(out / "split_leakage.csv", index=False)
        if figures:
            plot_class_distribution(cd, out / "class_distribution.png")
            plot_resolution_distribution(inv, out / "resolution_distribution.png")
            plot_sample_grid(root, inv, boxes, out / "sample_grid.png")
            plot_class_samples(root, inv, boxes, out / "class_samples.png")
        log(f"outputs written to {out} ({time.time() - t0:.1f}s)")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Audit the LoHi-WELD image dataset (read-only).")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="extracted weld-dataset folder")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    if not a.root.is_dir():
        sys.exit(f"Dataset folder not found: {a.root}. See data/image/raw/LoHi-WELD/SOURCE.json for the download.")
    audit(a.root, a.out, figures=not a.no_figures)


if __name__ == "__main__":
    main()
