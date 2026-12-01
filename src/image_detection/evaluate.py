"""Final, one-time evaluation of the selected YOLO11s checkpoint on the held-out TEST split.

Predeclared choices (fixed before looking at any test result; nothing is tuned on test data):
  * checkpoint: runs/yolo11s_bf16_full/weights/best.pt (selected on VALIDATION fitness); its SHA-256 is recorded
  * metrics: Ultralytics standard detection evaluation (conf >= 0.001, NMS IoU 0.7, imgsz 800, batch 16)
  * confusion matrix + fixed operating point: conf = 0.25 (Ultralytics predict default, the same threshold already
    used for the validation analysis), Ultralytics matching for the matrix
  * example images: predictions at conf 0.25, greedy same-class matching at IoU >= 0.5; examples chosen by rule
    (no manual picking): best F1, most false positives, most missed boxes; ties broken by file name
  * validation is re-evaluated with the identical code path only to make the val-vs-test comparison like for like
Outputs: results/image_detection/final_test_evaluation/ (refuses to overwrite).

Usage:
    python -m src.image_detection.evaluate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.image_detection.config import CLASS_NAMES, PROCESSED_ROOT, RESULTS_DIR

RUN = "yolo11s_bf16_full"
WEIGHTS = RESULTS_DIR / "runs" / RUN / "weights" / "best.pt"
OUT = RESULTS_DIR / "final_test_evaluation"
IMGSZ, BATCH = 800, 16
OPERATING_CONF = 0.25
MATCH_IOU = 0.5
CLASS_COLORS = {0: (42, 120, 214), 1: (235, 104, 52), 2: (27, 175, 122), 3: (237, 161, 0)}


# --------------------------------------------------------------------------- helpers
def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_subset_yaml(out: Path, name: str, images: list[Path]) -> Path:
    """Ultralytics dataset YAML whose 'test' entry is an explicit image list (labels resolved images->labels)."""
    lst = out / f"{name}.txt"
    lst.write_text("\n".join(p.as_posix() for p in images) + "\n", encoding="utf-8")
    y = out / f"{name}.yaml"
    y.write_text("\n".join([f'path: "{PROCESSED_ROOT.as_posix()}"', "train: images/train", "val: images/val",
                            f'test: "{lst.as_posix()}"', "names:"] +
                           [f"  {i}: {c}" for i, c in enumerate(CLASS_NAMES)]) + "\n", encoding="utf-8")
    return y


def metrics_dict(r) -> dict:
    """Overall + per-class metrics from an Ultralytics DetMetrics result."""
    b = r.box
    per = {}
    for j, ci in enumerate(r.ap_class_index):
        per[CLASS_NAMES[int(ci)]] = {"precision": float(b.p[j]), "recall": float(b.r[j]),
                                    "AP50": float(b.ap50[j]), "AP50_95": float(b.ap[j])}
    return {"precision": float(b.mp), "recall": float(b.mr), "mAP50": float(b.map50), "mAP50_95": float(b.map),
            "per_class": per}


def val(model, data: Path, split: str, out: Path, name: str, conf: float | None = None, plots: bool = True):
    kw = dict(data=str(data), split=split, imgsz=IMGSZ, batch=BATCH, plots=plots, project=str(out), name=name,
              exist_ok=False, verbose=False)
    if conf is not None:
        kw["conf"] = conf
    return model.val(**kw)


def read_labels(p: Path, w: int, h: int) -> np.ndarray:
    rows = []
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                c, xc, yc, bw, bh = ln.split()
                xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
                rows.append([int(c), xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2])
    return np.array(rows, dtype=float).reshape(-1, 5)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])   # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(gt: np.ndarray, pred: np.ndarray, thr: float = MATCH_IOU) -> tuple[np.ndarray, np.ndarray]:
    """Greedy same-class matching by descending confidence. pred rows: cls, x1, y1, x2, y2, conf.
    Returns (pred_is_tp, gt_is_matched)."""
    tp = np.zeros(len(pred), bool)
    hit = np.zeros(len(gt), bool)
    if len(pred) and len(gt):
        ious = iou(pred[:, 1:5], gt[:, 1:5])
        for i in np.argsort(-pred[:, 5]):
            cand = np.where((gt[:, 0] == pred[i, 0]) & ~hit & (ious[i] >= thr))[0]
            if len(cand):
                j = cand[np.argmax(ious[i, cand])]
                tp[i], hit[j] = True, True
    return tp, hit


# --------------------------------------------------------------------------- examples
def predict_and_match(model, images: list[Path], split: str = "test") -> tuple[pd.DataFrame, dict]:
    rows, store = [], {}
    for k in range(0, len(images), BATCH):
        chunk = images[k:k + BATCH]
        for p, r in zip(chunk, model.predict([str(x) for x in chunk], imgsz=IMGSZ, conf=OPERATING_CONF, verbose=False)):
            h, w = r.orig_shape
            gt = read_labels(PROCESSED_ROOT / "labels" / split / f"{p.stem}.txt", w, h)
            b = r.boxes
            pred = np.c_[b.cls.cpu().numpy(), b.xyxy.cpu().numpy(), b.conf.cpu().numpy()] if len(b) else np.zeros((0, 6))
            tp, hit = match(gt, pred)
            store[p.stem] = (p, gt, pred, tp, hit)
            n_tp, n_fp, n_fn = int(tp.sum()), int((~tp).sum()), int((~hit).sum())
            rows.append({"stem": p.stem, "resolution": "low" if p.stem.count("_") > 2 else "high", "n_gt": len(gt),
                         "pred": len(pred), "tp": n_tp, "fp": n_fp, "fn": n_fn,
                         "f1": 2 * n_tp / max(2 * n_tp + n_fp + n_fn, 1),
                         **{f"fp_{c}": int(((~tp) & (pred[:, 0] == i)).sum()) for i, c in enumerate(CLASS_NAMES)},
                         **{f"fn_{c}": int(((~hit) & (gt[:, 0] == i)).sum()) for i, c in enumerate(CLASS_NAMES)}})
    return pd.DataFrame(rows), store


def draw(item, scale_low: int = 4):
    from PIL import Image, ImageDraw
    p, gt, pred, tp, hit = item
    im = Image.open(p).convert("RGB")
    s = scale_low if im.width < 400 else 1
    if s > 1:
        im = im.resize((im.width * s, im.height * s), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for g, ok in zip(gt, hit):                       # ground truth: thin white; missed GT: thick dashed-look magenta
        box = [v * s for v in g[1:5]]
        if ok:
            d.rectangle(box, outline=(255, 255, 255), width=1)
        else:
            d.rectangle(box, outline=(214, 51, 160), width=3)
    for q, ok in zip(pred, tp):                      # predictions: class colour if correct, red if false positive
        box = [v * s for v in q[1:5]]
        col = CLASS_COLORS[int(q[0])] if ok else (208, 59, 59)
        d.rectangle(box, outline=col, width=2)
        d.text((box[0] + 2, max(box[1] - 11, 0)), f"{CLASS_NAMES[int(q[0])][:5]} {q[5]:.2f}", fill=col)
    return im


def example_sheet(store: dict, stems: list[str], title: str, path: Path, per_image: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(len(stems), 1, figsize=(12, 2.3 * len(stems)))
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, stems):
        r = per_image.set_index("stem").loc[s]
        ax.imshow(draw(store[s]))
        ax.set_title(f"{s} ({r.resolution}) — GT {r.n_gt}, TP {r.tp}, FP {r.fp}, missed {r.fn}", fontsize=9, loc="left")
        ax.axis("off")
    handles = [Patch(edgecolor=tuple(v / 255 for v in CLASS_COLORS[i]), facecolor="none", label=f"correct {c}")
               for i, c in enumerate(CLASS_NAMES)]
    handles += [Patch(edgecolor=(208 / 255, 59 / 255, 59 / 255), facecolor="none", label="false positive"),
                Patch(edgecolor=(214 / 255, 51 / 255, 160 / 255), facecolor="none", label="missed ground truth"),
                Patch(edgecolor="0.6", facecolor="none", label="matched ground truth (white)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(title + f" (test split, conf >= {OPERATING_CONF}, IoU >= {MATCH_IOU})", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def choose(per_image: pd.DataFrame, key: str, ascending: bool, n_each: int = 3, min_gt: int = 0) -> list[str]:
    """Deterministic example selection: n_each per resolution, sorted by `key` then stem."""
    out = []
    for res in ("high", "low"):
        d = per_image[(per_image.resolution == res) & (per_image.n_gt >= min_gt)]
        d = d.sort_values([key, "n_gt", "stem"], ascending=[ascending, False, True])
        out += d.stem.head(n_each).tolist()
    return out


# --------------------------------------------------------------------------- main
def evaluate(out: Path = OUT, split: str = "test") -> dict:
    """split="val" is only for a dry run of this pipeline (writes to another folder); the report uses "test"."""
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    if out.exists():
        raise FileExistsError(f"{out} exists; the final test evaluation is run once and never overwritten")
    out.mkdir(parents=True)
    t0 = time.time()
    data = PROCESSED_ROOT / "dataset.yaml"
    run_cfg = json.loads((WEIGHTS.parents[1] / "run_config.json").read_text(encoding="utf-8"))
    model = YOLO(str(WEIGHTS))
    summary = {"evaluated_split": split, "checkpoint": str(WEIGHTS), "checkpoint_sha256": sha256(WEIGHTS),
               "training_run": RUN, "precision_mode": run_cfg.get("precision_mode"),
               "dataset_manifest_sha256": sha256(PROCESSED_ROOT / "manifest.csv"),
               "dataset_manifest_sha256_at_training": run_cfg.get("dataset_manifest_sha256"),
               "evaluation_settings": {"imgsz": IMGSZ, "batch": BATCH, "metrics_conf": 0.001, "nms_iou": 0.7,
                                       "operating_conf": OPERATING_CONF, "example_match_iou": MATCH_IOU},
               "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if summary["dataset_manifest_sha256"] != summary["dataset_manifest_sha256_at_training"]:
        raise RuntimeError("derived dataset changed since training; stopping")

    # 1) standard metrics: test, and validation through the identical code path
    r_test = val(model, data, split, out, f"ultralytics_{split}")
    summary["test"] = metrics_dict(r_test)
    r_val = val(model, data, "val", out, "ultralytics_val_same_code_path", plots=False)
    summary["validation_same_code_path"] = metrics_dict(r_val)

    # 2) confusion matrix at the predeclared operating point
    r_cm = val(model, data, split, out, f"ultralytics_{split}_conf025", conf=OPERATING_CONF)
    cm = r_cm.confusion_matrix.matrix.astype(int)
    names = CLASS_NAMES + ["background"]
    pd.DataFrame(cm, index=[f"pred_{n}" for n in names], columns=[f"true_{n}" for n in names]) \
        .to_csv(out / "confusion_matrix_test_conf025.csv")
    tp, gt_n, pred_n = np.diag(cm)[:4], cm[:, :4].sum(0), cm[:4, :].sum(1)
    summary["test_operating_point_conf025_from_confusion_matrix"] = {
        c: {"gt": int(gt_n[i]), "tp": int(tp[i]), "recall": float(tp[i] / gt_n[i]),
            "precision": float(tp[i] / pred_n[i]) if pred_n[i] else None} for i, c in enumerate(CLASS_NAMES)}

    # 3) subgroups (test only): resolution and high-resolution name prefix
    man = pd.read_csv(PROCESSED_ROOT / "manifest.csv")
    test = man[man.split == split]
    groups = {"test_high_resolution": test[test.resolution == "high"], "test_low_resolution": test[test.resolution == "low"]}
    for pre, g in test[test.resolution == "high"].groupby(test.stem.str.split("_").str[0]):
        groups[f"test_high_prefix_{pre}"] = g
    sub_dir = out / "subsets"
    sub_dir.mkdir()
    subgroup = {}
    for name, g in groups.items():
        imgs = [PROCESSED_ROOT / "images" / split / f"{s}.jpg" for s in g.stem]
        y = write_subset_yaml(sub_dir, name, imgs)
        r = val(model, y, "test", sub_dir, f"run_{name}", plots=False)
        subgroup[name] = {"images": len(g), "boxes": int(g.n_boxes.sum()), **metrics_dict(r)}
    summary["test_subgroups"] = subgroup

    # 4) example detections at the operating point
    imgs = sorted((PROCESSED_ROOT / "images" / split).glob("*.jpg"))
    per_image, store = predict_and_match(model, imgs, split)
    per_image.to_csv(out / "test_per_image_matches_conf025.csv", index=False)
    tot = per_image[["n_gt", "pred", "tp", "fp", "fn"]].sum().rename({"n_gt": "gt"})
    summary["test_matching_conf025_iou05"] = {
        **{k: int(tot[k]) for k in ("gt", "pred", "tp", "fp", "fn")},
        "precision": float(tot["tp"] / max(tot["pred"], 1)), "recall": float(tot["tp"] / max(tot["gt"], 1)),
        "fp_by_class": {c: int(per_image[f"fp_{c}"].sum()) for c in CLASS_NAMES},
        "missed_by_class": {c: int(per_image[f"fn_{c}"].sum()) for c in CLASS_NAMES}}
    ex = out / "examples"
    ex.mkdir()
    example_sheet(store, choose(per_image, "f1", ascending=False, min_gt=3), "Representative correct detections (highest F1)",
                  ex / "correct_detections.png", per_image)
    example_sheet(store, choose(per_image, "fp", ascending=False), "Most false positives", ex / "false_positives.png", per_image)
    example_sheet(store, choose(per_image, "fn", ascending=False), "Most missed ground-truth boxes",
                  ex / "missed_detections.png", per_image)
    rng = np.random.default_rng(42)                                   # unbiased sample (not selected by outcome)
    rand = sorted(rng.choice(per_image.stem.to_numpy(), 6, replace=False).tolist())
    example_sheet(store, rand, "Random test images (seed 42)", ex / "random_test_images.png", per_image)

    summary["runtime_s"] = round(time.time() - t0, 1)
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = []
    for split_name, m in (("validation", summary["validation_same_code_path"]), (split, summary["test"])):
        rows.append({"split": split_name, "class": "all", **{k: m[k] for k in ("precision", "recall", "mAP50", "mAP50_95")}})
        for c, v in m["per_class"].items():
            rows.append({"split": split_name, "class": c, "precision": v["precision"], "recall": v["recall"],
                         "mAP50": v["AP50"], "mAP50_95": v["AP50_95"]})
    pd.DataFrame(rows).to_csv(out / "val_vs_test_metrics.csv", index=False)
    pd.DataFrame([{"subset": k, "images": v["images"], "boxes": v["boxes"], "precision": v["precision"],
                   "recall": v["recall"], "mAP50": v["mAP50"], "mAP50_95": v["mAP50_95"]} for k, v in subgroup.items()]) \
        .to_csv(out / "test_subgroup_metrics.csv", index=False)
    return summary


def main() -> None:
    argparse.ArgumentParser(description="One-time final test evaluation of best.pt").parse_args()
    s = evaluate()
    print(json.dumps({k: s[k] for k in ("test", "validation_same_code_path", "test_subgroups",
                                        "test_operating_point_conf025_from_confusion_matrix",
                                        "test_matching_conf025_iou05", "runtime_s")}, indent=1))


if __name__ == "__main__":
    main()
