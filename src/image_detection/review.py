"""Training review figures and summary for one run (validation data only; never touches the test split).

Usage:
    python -m src.image_detection.review --run yolo11s_bf16_full
Writes results/image_detection/training_review/<run>/:
    training_curves.png, stability_monitor.png, training_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.image_detection.config import RESULTS_DIR

RUNS = RESULTS_DIR / "runs"
SERIES = {"train": "#2a78d6", "val": "#eb6834"}
INK_2, GRID = "#52514e", "#e1e0d9"


def fitness(res: pd.DataFrame) -> pd.Series:
    """Ultralytics' default model-selection metric (validation): 0.1 * mAP@0.5 + 0.9 * mAP@0.5:0.95."""
    return 0.1 * res["metrics/mAP50(B)"] + 0.9 * res["metrics/mAP50-95(B)"]


def load(run: str) -> tuple[pd.DataFrame, list[dict], dict]:
    d = RUNS / run
    res = pd.read_csv(d / "results.csv")
    res.columns = [c.strip() for c in res.columns]
    recs = [json.loads(line) for line in (d / "stability.jsonl").read_text(encoding="utf-8").splitlines() if line]
    cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    return res, recs, cfg


def _axes_style(ax, title):
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_curves(res: pd.DataFrame, best_epoch: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, comp in zip(axes[0], ("box", "cls", "dfl")):
        ax.plot(res.epoch, res[f"train/{comp}_loss"], color=SERIES["train"], lw=2, label="train")
        ax.plot(res.epoch, res[f"val/{comp}_loss"], color=SERIES["val"], lw=2, label="validation")
        ax.axvline(best_epoch, color=INK_2, lw=1, ls="--")
        _axes_style(ax, f"{comp} loss")
        ax.set_xlabel("epoch")
    axes[0, 0].legend(frameon=False)
    for ax, (col, name) in zip(axes[1], (("metrics/mAP50(B)", "mAP@0.5"), ("metrics/mAP50-95(B)", "mAP@0.5:0.95"))):
        ax.plot(res.epoch, res[col], color=SERIES["val"], lw=2)
        ax.axvline(best_epoch, color=INK_2, lw=1, ls="--")
        ax.annotate(f"best epoch {best_epoch}: {res.loc[res.epoch == best_epoch, col].iloc[0]:.3f}",
                    (best_epoch, res.loc[res.epoch == best_epoch, col].iloc[0]), textcoords="offset points",
                    xytext=(6, -14), fontsize=8, color=INK_2)
        _axes_style(ax, f"validation {name}")
        ax.set_xlabel("epoch")
    ax = axes[1, 2]
    ax.plot(res.epoch, res["metrics/precision(B)"], color=SERIES["train"], lw=2, label="precision")
    ax.plot(res.epoch, res["metrics/recall(B)"], color=SERIES["val"], lw=2, label="recall")
    ax.axvline(best_epoch, color=INK_2, lw=1, ls="--")
    _axes_style(ax, "validation precision / recall")
    ax.set_xlabel("epoch")
    ax.legend(frameon=False)
    fig.suptitle("YOLO11s (BF16) training — dashed line = selected epoch (best validation fitness)", x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_stability(recs: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r for r in recs if "val/box_loss" in r["val_metrics"]]      # training epochs (excludes final best.pt check)
    e = [r["epoch"] for r in ep]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    series = [([100 * r["ema_fp32_eval"]["anchors_score_gt_0.5"] for r in ep], "anchors with score > 0.5 (%)", 5.0,
               "stop threshold 5%"),
              ([r["ema_fp32_eval"]["logit_max"] for r in ep], "max raw class logit", None, None),
              ([r["gpu_peak_reserved_gb"] for r in ep], "peak GPU memory reserved (GB)", r0 := ep[0]["gpu_total_gb"],
               f"GPU total {r0} GB"),
              ([r["epoch_seconds"] for r in ep], "epoch time (s)", None, None)]
    for ax, (y, title, ref, ref_lab) in zip(axes, series):
        ax.plot(e, y, color=SERIES["train"], lw=2)
        if ref is not None:
            ax.axhline(ref, color="#d03b3b", lw=1, ls="--", label=ref_lab)
            ax.legend(frameon=False, fontsize=8)
        _axes_style(ax, title)
        ax.set_xlabel("epoch")
    fig.suptitle("Stability monitor (EMA model, FP32 eval mode, 32 fixed validation images)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def review(run: str) -> dict:
    res, recs, cfg = load(run)
    f = fitness(res)
    best = int(res.epoch[f.idxmax()])
    ep = [r for r in recs if "val/box_loss" in r["val_metrics"]]
    out = RESULTS_DIR / "training_review" / run
    out.mkdir(parents=True, exist_ok=True)
    plot_curves(res, best, out / "training_curves.png")
    plot_stability(recs, out / "stability_monitor.png")
    b = res[res.epoch == best].iloc[0]
    summary = {
        "run": run, "precision_mode": cfg.get("precision_mode"), "train_args": cfg["train_args"],
        "epochs_run": int(res.epoch.max()), "best_epoch": best,
        "selection_metric": "validation fitness = 0.1*mAP@0.5 + 0.9*mAP@0.5:0.95 (Ultralytics best.pt)",
        "best_epoch_validation": {"precision": float(b["metrics/precision(B)"]), "recall": float(b["metrics/recall(B)"]),
                                  "mAP50": float(b["metrics/mAP50(B)"]), "mAP50_95": float(b["metrics/mAP50-95(B)"])},
        "final_best_pt_validation": {k: float(v) for k, v in recs[-1]["val_metrics"].items()},
        "training_seconds": cfg.get("training_seconds"),
        "stability": {"records": len(ep), "stop_reasons": cfg.get("stability_stop_reason"),
                      "max_anchor_saturation": max(r["ema_fp32_eval"]["anchors_score_gt_0.5"] for r in ep),
                      "max_logit": max(r["ema_fp32_eval"]["logit_max"] for r in ep),
                      "batch_sizes": sorted({r["batch_size"] for r in ep}),
                      "peak_gpu_reserved_gb": max(r["gpu_peak_reserved_gb"] for r in ep),
                      "gpu_total_gb": ep[0]["gpu_total_gb"],
                      "epoch_seconds_median": float(pd.Series([r["epoch_seconds"] for r in ep]).median())},
        "test_split_used": False,
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Review figures for a training run (validation only).")
    ap.add_argument("--run", required=True)
    print(json.dumps(review(ap.parse_args().run), indent=2))


if __name__ == "__main__":
    main()
