"""Acquisition-grouped train / validation / test split for LoHi-WELD.

Groups (an entire group always lands in ONE split):
  * low resolution: the acquisition id in the file name (YYMMDD_HHMMSS_counter_CAMn). Every acquisition
    has exactly two crops (_0, _1); both always go to the same split.
  * high resolution: no acquisition id can be recovered (uniform archive timestamps, no EXIF, consecutive
    ids no more similar than random pairs; see README). Each image is its own group. The undocumented
    name prefix (25..29) is used for STRATIFICATION so every split contains every prefix, and test
    results are reported per prefix.

Method: sklearn StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42); folds 0-2 -> test,
3-5 -> validation, 6-19 -> train (about 70 / 15 / 15). Strata = resolution | prefix (high) | contains pore
(the rarest class by image count), so the rare class is spread over all splits.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.image_detection.config import SEED, SPLIT_FOLDS, TEST_FOLDS, VAL_FOLDS

LOW_NAME = re.compile(r"^(\d{6}_\d{6}_\d{10}_CAM\d+)_[A-Z]+_\d+$")


def group_id(stem: str, resolution: str) -> str:
    if resolution == "low":
        m = LOW_NAME.match(stem)
        if not m:
            raise ValueError(f"unexpected low-resolution file name: {stem}")
        return f"low:{m.group(1)}"
    return f"high:{stem}"


def stratum(row) -> str:
    pre = row.stem.split("_")[0] if row.resolution == "high" else "-"
    return f"{row.resolution}|{pre}|pore{int(row.n_pore > 0)}"


def assign_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Return df with 'group', 'stratum' and 'split' columns (deterministic for a given seed)."""
    df = df.sort_values(["resolution", "stem"]).reset_index(drop=True).copy()
    df["group"] = [group_id(s, r) for s, r in zip(df.stem, df.resolution)]
    df["stratum"] = [stratum(r) for r in df.itertuples()]
    sgkf = StratifiedGroupKFold(n_splits=SPLIT_FOLDS, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(df)), df.stratum, df.group)):
        fold[test_idx] = k
    if (fold < 0).any():
        raise RuntimeError("some images received no fold")
    df["fold"] = fold
    df["split"] = np.where(np.isin(fold, TEST_FOLDS), "test", np.where(np.isin(fold, VAL_FOLDS), "val", "train"))
    return df


def split_problems(df: pd.DataFrame) -> list[str]:
    """Integrity checks; empty list = OK."""
    p = []
    per_group = df.groupby("group").split.nunique()
    if (per_group > 1).any():
        p.append(f"{int((per_group > 1).sum())} groups span more than one split")
    if df.stem.duplicated().any():
        p.append("an image appears more than once")
    if not set(df.split) <= {"train", "val", "test"}:
        p.append("unknown split name")
    low = df[df.resolution == "low"]
    if len(low) and (low.groupby("group").size() != 2).any():
        p.append("a low-resolution acquisition does not have exactly 2 crops")
    for s in ("train", "val", "test"):
        if not (df.split == s).any():
            p.append(f"split {s} is empty")
    return p


def split_summary(df: pd.DataFrame, class_names: list[str]) -> pd.DataFrame:
    rows = []
    for (res, split), g in df.groupby(["resolution", "split"]):
        rows.append({"resolution": res, "split": split, "images": len(g), "groups": g.group.nunique(),
                     "boxes": int(g.n_boxes.sum()), "images_without_boxes": int((g.n_boxes == 0).sum()),
                     **{f"boxes_{c}": int(g[f"n_{c}"].sum()) for c in class_names},
                     **{f"images_with_{c}": int((g[f"n_{c}"] > 0).sum()) for c in class_names}})
    for split, g in df.groupby("split"):
        rows.append({"resolution": "all", "split": split, "images": len(g), "groups": g.group.nunique(),
                     "boxes": int(g.n_boxes.sum()), "images_without_boxes": int((g.n_boxes == 0).sum()),
                     **{f"boxes_{c}": int(g[f"n_{c}"].sum()) for c in class_names},
                     **{f"images_with_{c}": int((g[f"n_{c}"] > 0).sum()) for c in class_names}})
    out = pd.DataFrame(rows)
    order = {"train": 0, "val": 1, "test": 2}
    return out.sort_values(["resolution", "split"], key=lambda s: s.map(order) if s.name == "split" else s) \
              .reset_index(drop=True)
