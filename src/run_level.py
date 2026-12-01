"""Run-level (and segment-level) analysis of held-out predictions on the REAL welding data.

Why this is careful about ground truth
--------------------------------------
Labels in this dataset are per 2 ms window, and most (exp_id, welding_run_id) runs contain
MIXED labels: typically several contiguous labelled segments (~350 windows) separated by
unlabelled (-1) gaps, and segments within one run can differ (e.g. 0 -1 0 -1 0 -1 1).
So a run does not have one ground-truth label. This module therefore does NOT assign a
run label by majority vote. Instead it reports:

  * Run level (no single run label):
      counts of total / labelled / unlabelled / actual bad / actual good windows,
      the actual bad fraction among labelled windows, and the predicted bad percentage
      (over all, labelled-only and unlabelled-only windows). Agreement is measured as the
      error/correlation between *actual bad fraction* and *predicted bad fraction*.
      Runs whose labelled windows are all one class ("pure" runs) are additionally scored
      with a PRE-DECLARED rule (run predicted bad if >= 50% of its labelled windows are
      predicted bad). That rule is fixed in advance, not tuned. Mixed runs are excluded
      from that classification because they have no single true label.
  * Segment level: a segment is a maximal contiguous block of identical label inside a run
      (in file order). Labelled segments have exactly one label by construction, so they can
      be classified with the same pre-declared 50% rule. Caveat: segment boundaries come from
      the labels, so this is an "oracle-segmented" analysis, not a deployable procedure.

Generalisation guarantees
-------------------------
Predictions come only from Leave-One-Experiment-Out models (src.evaluation): every window
(labelled or unlabelled) is predicted by the model trained on the OTHER experiments' labelled
windows. Held-out labels are never passed to fit/predict; they are joined afterwards for
scoring only. The model's default decision (P(bad) >= 0.5 via .predict) is used, with no
threshold tuning. Window-level results in results/real_data_baselines/ are NOT modified;
the window predictions for labelled rows are re-checked against them.

Usage:
    python -m src.run_level
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score)

from src import config
from src.evaluation import OUTPUT_DIR as WINDOW_RESULTS_DIR
from src.evaluation import build_models, feature_matrix, load_features, loeo_folds, validate_folds

OUTPUT_DIR = config.RESULTS_DIR / "real_data_run_level"
RUN_KEY = ["exp_id", "welding_run_id"]
DECISION_RULE = 0.5          # pre-declared: unit predicted bad if >= 50% of its windows are predicted bad
POS_LABEL = 0                # bad


# --------------------------------------------------------------------------- predictions
def predict_all_heldout(df: pd.DataFrame, model_factory: Callable[[], dict] = build_models,
                        verbose: bool = True) -> pd.DataFrame:
    """Predict EVERY window of each held-out experiment (labelled and unlabelled) with the LOEO
    model trained on the other experiments' labelled windows. Labels of the held-out experiment
    are never given to the model; they are attached afterwards as `label` for scoring."""
    df = df.reset_index(drop=True)
    folds = loeo_folds(df)
    validate_folds(df, folds)
    X = feature_matrix(df)
    y = df["label"].to_numpy()
    exp = df["exp_id"].to_numpy()
    parts = []
    for f in folds:
        if not f.valid:
            raise ValueError(f"fold exp {f.test_experiment} invalid: {f.problems}")
        heldout = np.flatnonzero(exp == f.test_experiment)          # all windows, incl. -1
        assert not np.isin(exp[f.train_idx], [f.test_experiment]).any()
        for name, proto in model_factory().items():
            t0 = time.time()
            model = clone(proto).fit(X.iloc[f.train_idx], y[f.train_idx])
            Xh = X.iloc[heldout]
            pred = model.predict(Xh)
            classes = list(model.classes_)
            p_bad = (model.predict_proba(Xh)[:, classes.index(POS_LABEL)]
                     if hasattr(model, "predict_proba") else (pred == POS_LABEL).astype(float))
            parts.append(pd.DataFrame({
                "row": heldout, "model": name, "test_experiment": f.test_experiment,
                "exp_id": exp[heldout], "welding_run_id": df["welding_run_id"].to_numpy()[heldout],
                "label": y[heldout], "y_pred": pred.astype(np.int8), "p_bad": p_bad,
            }))
            if verbose:
                print(f"  {name:20s} | held-out exp {f.test_experiment} | trained on {len(f.train_idx):7,d} "
                      f"labelled windows | predicted {len(heldout):7,d} windows | {time.time() - t0:5.1f}s",
                      flush=True)
    win = pd.concat(parts, ignore_index=True)
    win["segment"] = segment_ids(df)[win["row"].to_numpy()]
    return win


def segment_ids(df: pd.DataFrame) -> np.ndarray:
    """Within each (exp, run), number maximal contiguous blocks of identical label (file order)."""
    key_change = (df["exp_id"].ne(df["exp_id"].shift()) | df["welding_run_id"].ne(df["welding_run_id"].shift()))
    label_change = df["label"].ne(df["label"].shift())
    block = (key_change | label_change).cumsum()
    first_block_of_run = block.groupby([df["exp_id"], df["welding_run_id"]]).transform("min")
    return (block - first_block_of_run).to_numpy()


def check_against_saved(win: pd.DataFrame, saved_path: Path) -> dict:
    """Labelled-window predictions must reproduce the saved window-level OOF predictions."""
    if not saved_path.exists():
        return {"checked": False, "note": f"{saved_path} not found"}
    saved = pd.read_parquet(saved_path)
    lab = win[win["label"] != -1][["row", "model", "y_pred"]]
    m = saved.merge(lab, on=["row", "model"], how="outer", suffixes=("_saved", "_new"), indicator=True)
    both = m[m["_merge"] == "both"]
    return {"checked": True, "saved_rows": len(saved), "new_labelled_rows": len(lab),
            "matched_rows": len(both), "unmatched_rows": int((m["_merge"] != "both").sum()),
            "identical_predictions": int((both["y_pred_saved"] == both["y_pred_new"]).sum())}


# --------------------------------------------------------------------------- summaries
def composition(n_bad: int, n_good: int) -> str:
    if n_bad == 0 and n_good == 0:
        return "unlabelled_only"
    if n_good == 0:
        return "all_bad"
    if n_bad == 0:
        return "all_good"
    return "mixed"


def run_summary(win: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, exp_id, welding_run_id). No single run-level ground-truth label."""
    w = win.assign(
        is_lab=win["label"] != -1, is_unlab=win["label"] == -1,
        act_bad=win["label"] == 0, act_good=win["label"] == 1, pb=win["y_pred"] == POS_LABEL,
    )
    w["pb_lab"] = w["pb"] & w["is_lab"]
    w["pb_unlab"] = w["pb"] & w["is_unlab"]
    g = w.groupby(["model"] + RUN_KEY, sort=True)
    out = g.agg(
        total_windows=("row", "size"), labelled_windows=("is_lab", "sum"),
        unlabelled_windows=("is_unlab", "sum"), actual_bad_windows=("act_bad", "sum"),
        actual_good_windows=("act_good", "sum"), predicted_bad_windows=("pb", "sum"),
        predicted_bad_labelled=("pb_lab", "sum"), predicted_bad_unlabelled=("pb_unlab", "sum"),
        mean_p_bad=("p_bad", "mean"), label_segments=("segment", "nunique"),
    ).reset_index()
    labelled_segments = (w[w["is_lab"]].groupby(["model"] + RUN_KEY)["segment"].nunique()
                         .rename("labelled_segments"))
    out = out.merge(labelled_segments, on=["model"] + RUN_KEY, how="left").fillna({"labelled_segments": 0})
    out["labelled_segments"] = out["labelled_segments"].astype(int)
    out["label_composition"] = [composition(b, gd) for b, gd in
                                zip(out["actual_bad_windows"], out["actual_good_windows"])]
    out["mixed_labels"] = out["label_composition"] == "mixed"
    lab = out["labelled_windows"].replace(0, np.nan)
    unl = out["unlabelled_windows"].replace(0, np.nan)
    out["actual_bad_fraction_labelled"] = out["actual_bad_windows"] / lab
    out["predicted_bad_pct_all"] = 100 * out["predicted_bad_windows"] / out["total_windows"]
    out["predicted_bad_pct_labelled"] = 100 * out["predicted_bad_labelled"] / lab
    out["predicted_bad_pct_unlabelled"] = 100 * out["predicted_bad_unlabelled"] / unl
    out["abs_error_bad_fraction"] = (out["predicted_bad_pct_labelled"] / 100
                                     - out["actual_bad_fraction_labelled"]).abs()
    return out


def segment_summary(win: pd.DataFrame) -> pd.DataFrame:
    """Labelled segments only (single label by construction)."""
    lab = win[win["label"] != -1]
    g = lab.assign(pb=lab["y_pred"] == POS_LABEL).groupby(["model"] + RUN_KEY + ["segment"])
    out = g.agg(label=("label", "first"), n_labels=("label", "nunique"), windows=("row", "size"),
                first_row=("row", "min"), predicted_bad_windows=("pb", "sum"),
                mean_p_bad=("p_bad", "mean")).reset_index()
    assert (out["n_labels"] == 1).all(), "segment with more than one label"
    out = out.drop(columns="n_labels")
    out["predicted_bad_pct"] = 100 * out["predicted_bad_windows"] / out["windows"]
    out["segment_pred"] = np.where(out["predicted_bad_pct"] >= 100 * DECISION_RULE, 0, 1)
    return out


def _cls_metrics(y_true, y_pred) -> dict:
    if len(y_true) == 0:
        return {k: np.nan for k in ("accuracy", "precision", "recall", "f1", "balanced_accuracy")}
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "balanced_accuracy": (balanced_accuracy_score(y_true, y_pred)
                              if len(set(y_true)) > 1 else np.nan),
    }


def _corr(a, b, fn):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(fn(a, b)[0])


def run_level_metrics(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, scope), g in _scopes(runs):
        lab = g[g["labelled_windows"] > 0]
        pure = g[g["label_composition"].isin(["all_bad", "all_good"])]
        y_true = np.where(pure["label_composition"] == "all_bad", 0, 1)
        y_pred = np.where(pure["predicted_bad_pct_labelled"] >= 100 * DECISION_RULE, 0, 1)
        r = {"model": model, "scope": scope, "runs": len(g),
             "runs_unlabelled_only": int((g["label_composition"] == "unlabelled_only").sum()),
             "runs_mixed": int(g["mixed_labels"].sum()),
             "runs_all_bad": int((g["label_composition"] == "all_bad").sum()),
             "runs_all_good": int((g["label_composition"] == "all_good").sum()),
             "runs_with_labels": len(lab),
             "bad_fraction_mae": lab["abs_error_bad_fraction"].mean(),
             "bad_fraction_pearson": _corr(lab["actual_bad_fraction_labelled"],
                                           lab["predicted_bad_pct_labelled"] / 100, pearsonr),
             "bad_fraction_spearman": _corr(lab["actual_bad_fraction_labelled"],
                                            lab["predicted_bad_pct_labelled"] / 100, spearmanr),
             "mixed_runs_bad_fraction_mae": g.loc[g["mixed_labels"], "abs_error_bad_fraction"].mean(),
             "pure_runs_scored": len(pure)}
        r.update({f"pure_runs_{k}": v for k, v in _cls_metrics(y_true, y_pred).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def segment_level_metrics(segs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, scope), g in _scopes(segs):
        r = {"model": model, "scope": scope, "segments": len(g),
             "bad_segments": int((g["label"] == 0).sum()), "good_segments": int((g["label"] == 1).sum()),
             "median_windows_per_segment": float(g["windows"].median())}
        r.update(_cls_metrics(g["label"].to_numpy(), g["segment_pred"].to_numpy()))
        rows.append(r)
    return pd.DataFrame(rows)


def within_run_discrimination(segs: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """For MIXED runs only: window-weighted predicted-bad % on the run's bad segments minus that on
    its good segments. Positive = the model separates bad from good *inside the same run*.
    Requires no run-level label."""
    mixed = runs.loc[runs["mixed_labels"], ["model"] + RUN_KEY]
    s = segs.merge(mixed, on=["model"] + RUN_KEY)
    if s.empty:
        return pd.DataFrame(columns=["model"] + RUN_KEY + ["pred_bad_pct_on_bad_segments",
                                                          "pred_bad_pct_on_good_segments", "difference_pts"])
    s = s.assign(wpb=s["predicted_bad_pct"] * s["windows"])
    agg = s.groupby(["model"] + RUN_KEY + ["label"]).agg(wpb=("wpb", "sum"), n=("windows", "sum"))
    pct = (agg["wpb"] / agg["n"]).unstack("label")
    out = pd.DataFrame({"pred_bad_pct_on_bad_segments": pct[0], "pred_bad_pct_on_good_segments": pct[1]})
    out["difference_pts"] = out["pred_bad_pct_on_bad_segments"] - out["pred_bad_pct_on_good_segments"]
    return out.reset_index()


def _scopes(t: pd.DataFrame):
    for model, g in t.groupby("model", sort=False):
        yield (model, "all experiments"), g
        for e, ge in g.groupby("exp_id"):
            yield (model, f"exp {e}"), ge


# --------------------------------------------------------------------------- report
def format_report(check, runs, run_m, seg_m, win, runtime, wrd=None) -> str:
    f4 = lambda v: f"{v:.4f}"   # noqa: E731
    one = runs[runs["model"] == runs["model"].iloc[0]]
    comp = one.groupby("exp_id")["label_composition"].value_counts().unstack(fill_value=0)
    L = ["WeldSense-ML — RUN-LEVEL ANALYSIS OF HELD-OUT PREDICTIONS (REAL DATA)",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
         "",
         "WHAT THIS IS / IS NOT",
         "  - Predictions: Leave-One-Experiment-Out models; every window of an experiment is predicted",
         "    only by a model trained on the other experiments' labelled windows (labels 0/1).",
         "  - Held-out labels are never used for fitting, prediction or thresholds; they are joined",
         "    afterwards only to score. Model default decision (P(bad) >= 0.5); no tuning.",
         "  - Window-level metrics remain in results/real_data_baselines/ (unchanged). This report",
         "    is a SEPARATE run/segment-level summary.",
         "  - NO single run-level ground-truth label is assigned: no majority vote. Many runs contain",
         "    both bad and good labelled segments.",
         f"  - Pre-declared decision rule for pure runs and labelled segments: predicted bad if",
         f"    >= {DECISION_RULE:.0%} of its windows are predicted bad. Fixed in advance, not tuned.",
         "  - Runs and segments are unweighted (each counts once, regardless of length).",
         "",
         "CONSISTENCY CHECK vs saved window-level predictions",
         f"  {check}",
         "",
         "RUN COMPOSITION (by (exp_id, welding_run_id); same for both models)",
         comp.to_string(),
         f"  total runs: {len(one)} | mixed-label runs: {int(one['mixed_labels'].sum())} | "
         f"unlabelled-only runs: {int((one['label_composition'] == 'unlabelled_only').sum())}",
         f"  windows: {int(one['total_windows'].sum()):,} total, {int(one['labelled_windows'].sum()):,} labelled, "
         f"{int(one['unlabelled_windows'].sum()):,} unlabelled",
         f"  labelled segments per run: median {one['labelled_segments'].median():.0f}, "
         f"max {one['labelled_segments'].max()}",
         "",
         "RUN-LEVEL METRICS",
         "  bad_fraction_* compare actual bad fraction vs predicted bad fraction over LABELLED windows",
         "  in runs that have labels (mixed + pure). pure_runs_* = pre-declared 50% rule, pure runs only.",
         run_m.to_string(index=False, float_format=f4),
         "",
         "SEGMENT-LEVEL METRICS (labelled contiguous segments; oracle segmentation from labels)",
         seg_m.to_string(index=False, float_format=f4),
         "",
         "PREDICTION CONCENTRATION",]
    for model, g in runs[runs["labelled_windows"] > 0].groupby("model", sort=False):
        p = g["predicted_bad_pct_labelled"]
        L.append(f"  {model:20s}: {((p < 5) | (p > 95)).mean():.1%} of labelled runs have <5% or >95% of "
                 "labelled windows predicted bad")
    L += ["",
          "WITHIN-RUN DISCRIMINATION (mixed runs only; pred-bad % on bad segments minus on good segments",
          "of the SAME run; window-weighted; > 0 means the model separates bad from good inside a run)"]
    if wrd is not None and not wrd.empty:
        for model, g in wrd.groupby("model", sort=False):
            d = g["difference_pts"]
            L.append(f"  {model:20s}: {len(g)} mixed runs | median {d.median():.1f} pts | mean {d.mean():.1f} pts | "
                     f"bad segments scored higher in {(d > 0).mean():.0%} | |difference| < 5 pts in "
                     f"{(d.abs() < 5).mean():.0%}")
    L += ["",
          "UNLABELLED WINDOWS (no ground truth; descriptive only)"]
    for model, g in win[win["label"] == -1].groupby("model", sort=False):
        L.append(f"  {model:20s}: {len(g):,} unlabelled held-out windows, {100 * (g['y_pred'] == 0).mean():.1f}% "
                 "predicted bad")
    L += ["",
          "MIXED-LABEL RUNS — first 20 (Logistic Regression)",
          runs[(runs["model"] == "Logistic Regression") & runs["mixed_labels"]][
              RUN_KEY + ["total_windows", "labelled_windows", "actual_bad_windows", "actual_good_windows",
                         "actual_bad_fraction_labelled", "predicted_bad_pct_labelled", "predicted_bad_pct_all"]
          ].head(20).to_string(index=False, float_format=lambda v: f"{v:.3f}"),
          "",
          f"Runtime: {runtime:.1f} s"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run/segment-level analysis of LOEO predictions (real data).")
    ap.add_argument("--input", type=Path, default=config.REAL_FEATURES_PATH)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (a.output_dir / "run_level_report.txt").exists() and not a.overwrite:
        raise FileExistsError(f"{a.output_dir} already has results; pass --overwrite")

    t0 = time.time()
    df = load_features(a.input)
    win = predict_all_heldout(df)
    check = check_against_saved(win, WINDOW_RESULTS_DIR / "oof_predictions.parquet")
    runs = run_summary(win)
    segs = segment_summary(win)
    run_m = run_level_metrics(runs)
    seg_m = segment_level_metrics(segs)
    wrd = within_run_discrimination(segs, runs)

    a.output_dir.mkdir(parents=True, exist_ok=True)
    wrd.to_csv(a.output_dir / "within_run_discrimination.csv", index=False)
    win.to_parquet(a.output_dir / "heldout_window_predictions_all.parquet", index=False)
    runs.to_csv(a.output_dir / "run_summary.csv", index=False)
    segs.to_csv(a.output_dir / "segment_summary.csv", index=False)
    run_m.to_csv(a.output_dir / "run_level_metrics.csv", index=False)
    seg_m.to_csv(a.output_dir / "segment_level_metrics.csv", index=False)
    report = format_report(check, runs, run_m, seg_m, win, time.time() - t0, wrd)
    (a.output_dir / "run_level_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {a.output_dir}")


if __name__ == "__main__":
    main()
