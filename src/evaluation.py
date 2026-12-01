"""Experiment-aware evaluation of baseline models on the REAL welding features.

Leave-One-Experiment-Out (LOEO):
  * each fold holds out one complete experiment (all of its rows);
  * the remaining experiments are the training data;
  * only labels 0 (bad) and 1 (good) are used for fitting and scoring;
    label -1 (unlabelled) rows are excluded from both;
  * exp_id / welding_run_id / label are never model input features;
  * all preprocessing lives inside an sklearn Pipeline that is fitted on the
    training fold only; no hyperparameter selection uses test data
    (fixed, pre-declared hyperparameters).

Metrics use **bad (label 0) as the positive class** for precision / recall / F1, since
detecting bad welds is the goal. Confusion matrices are ordered [bad(0), good(1)]
(rows = actual, cols = predicted).

Usage (from project root):
    python -m src.evaluation
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.extract_real_features import FEATURE_COLUMNS, METADATA_COLS

OUTPUT_DIR = config.RESULTS_DIR / "real_data_baselines"
LABELLED = (0, 1)
POS_LABEL = 0                      # bad weld = positive class
CLASS_NAMES = {0: "bad", 1: "good"}
SEED = config.RANDOM_SEED


# --------------------------------------------------------------------------- data
def load_features(path: Path = config.REAL_FEATURES_PATH) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = [c for c in METADATA_COLS + FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Feature file is missing columns: {missing}")
    return df


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs: the 14 signal features only (never IDs or the label)."""
    X = df[FEATURE_COLUMNS]
    assert not set(X.columns) & set(METADATA_COLS)
    return X


def experiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    ct = pd.crosstab(df["exp_id"], df["label"]).reindex(columns=[-1, 0, 1], fill_value=0)
    out = pd.DataFrame({
        "rows": df.groupby("exp_id").size(),
        "unlabelled_-1": ct[-1],
        "bad_0": ct[0],
        "good_1": ct[1],
    })
    out["labelled_rows"] = out["bad_0"] + out["good_1"]
    out["bad_share_of_labelled"] = (out["bad_0"] / out["labelled_rows"].replace(0, np.nan)).round(4)
    out["unique_runs"] = df.groupby("exp_id")[["exp_id", "welding_run_id"]].apply(
        lambda g: len(g.drop_duplicates()))
    lab = df[df["label"].isin(LABELLED)]
    out["runs_with_labels"] = lab.groupby("exp_id")["welding_run_id"].nunique().reindex(out.index, fill_value=0)
    out["has_both_classes"] = (out["bad_0"] > 0) & (out["good_1"] > 0)
    out.index.name = "exp_id"
    return out.reset_index()


# --------------------------------------------------------------------------- splits
@dataclass
class Fold:
    test_experiment: int
    train_idx: np.ndarray          # positional indices into df (labelled rows only)
    test_idx: np.ndarray
    train_experiments: list[int]
    valid: bool = True
    problems: list[str] = field(default_factory=list)


def loeo_folds(df: pd.DataFrame) -> list[Fold]:
    """One fold per experiment; only labelled rows (0/1) enter train or test."""
    exp = df["exp_id"].to_numpy()
    labelled = np.isin(df["label"].to_numpy(), LABELLED)
    y = df["label"].to_numpy()
    folds = []
    for e in sorted(np.unique(exp).tolist()):
        test_idx = np.flatnonzero(labelled & (exp == e))
        train_idx = np.flatnonzero(labelled & (exp != e))
        f = Fold(e, train_idx, test_idx, sorted(np.unique(exp[train_idx]).tolist()))
        if len(test_idx) == 0:
            f.problems.append("no labelled test rows")
        if len(train_idx) == 0:
            f.problems.append("no labelled training rows")
        if set(np.unique(y[train_idx])) != set(LABELLED):
            f.problems.append(f"training labels {sorted(set(np.unique(y[train_idx])))} lack a class")
        if set(np.unique(y[test_idx])) != set(LABELLED):
            f.problems.append(f"test labels {sorted(set(np.unique(y[test_idx])))} lack a class "
                              "(precision/recall partly undefined)")
        f.valid = not f.problems
        folds.append(f)
    return folds


def validate_folds(df: pd.DataFrame, folds: list[Fold]) -> pd.DataFrame:
    """Hard leakage checks (raise) + a per-fold summary table."""
    exp = df["exp_id"].to_numpy()
    y = df["label"].to_numpy()
    all_exps = sorted(np.unique(exp).tolist())
    if sorted(f.test_experiment for f in folds) != all_exps:
        raise AssertionError("each experiment must be held out exactly once")
    rows = []
    for f in folds:
        tr_exps, te_exps = set(exp[f.train_idx]), set(exp[f.test_idx])
        if tr_exps & te_exps:
            raise AssertionError(f"fold {f.test_experiment}: experiment overlap {tr_exps & te_exps}")
        if te_exps - {f.test_experiment}:
            raise AssertionError(f"fold {f.test_experiment}: test contains other experiments")
        if np.intersect1d(f.train_idx, f.test_idx).size:
            raise AssertionError(f"fold {f.test_experiment}: row overlap")
        if (y[f.train_idx] == -1).any() or (y[f.test_idx] == -1).any():
            raise AssertionError(f"fold {f.test_experiment}: unlabelled rows in train/test")
        rows.append({
            "test_experiment": f.test_experiment,
            "train_experiments": " ".join(map(str, f.train_experiments)),
            "n_train": len(f.train_idx), "n_test": len(f.test_idx),
            "train_bad": int((y[f.train_idx] == 0).sum()), "train_good": int((y[f.train_idx] == 1).sum()),
            "test_bad": int((y[f.test_idx] == 0).sum()), "test_good": int((y[f.test_idx] == 1).sum()),
            "excluded_unlabelled_in_test_exp": int(((exp == f.test_experiment) & (y == -1)).sum()),
            "valid": f.valid, "problems": "; ".join(f.problems),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- models
def build_models(seed: int = SEED) -> dict:
    """Fixed hyperparameters (no tuning on test data)."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                           n_jobs=-1, random_state=seed)),
        ]),
    }


def score(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "tn_bad_as_bad": int(cm[0, 0]), "fp_bad_as_good": int(cm[0, 1]),
        "fn_good_as_bad": int(cm[1, 0]), "tp_good_as_good": int(cm[1, 1]),
    }


def run_loeo(
    df: pd.DataFrame,
    model_factory: Callable[[], dict] = build_models,
    keep_models: bool = False,
    verbose: bool = True,
) -> dict:
    df = df.reset_index(drop=True)
    folds = loeo_folds(df)
    split_table = validate_folds(df, folds)
    X_all = feature_matrix(df)
    y_all = df["label"].to_numpy()

    fold_rows, oof_parts, fitted, failures = [], [], {}, []
    for f in folds:
        if not f.valid:
            failures.append(f"fold exp {f.test_experiment} skipped: {'; '.join(f.problems)}")
            if verbose:
                print(f"[SKIP] fold exp {f.test_experiment}: {f.problems}")
            continue
        X_tr, y_tr = X_all.iloc[f.train_idx], y_all[f.train_idx]
        X_te, y_te = X_all.iloc[f.test_idx], y_all[f.test_idx]
        for name, proto in model_factory().items():
            t0 = time.time()
            model = clone(proto)
            try:
                model.fit(X_tr, y_tr)                 # training fold only
                pred = model.predict(X_te)
            except Exception as exc:                  # do not hide failed folds
                failures.append(f"{name} / exp {f.test_experiment}: {type(exc).__name__}: {exc}")
                if verbose:
                    print(f"[FAIL] {name} fold exp {f.test_experiment}: {exc}")
                continue
            m = score(y_te, pred)
            fold_rows.append({"model": name, "test_experiment": f.test_experiment,
                              "n_train": len(y_tr), "n_test": len(y_te), **m,
                              "fit_seconds": round(time.time() - t0, 2)})
            oof_parts.append(pd.DataFrame({
                "row": f.test_idx, "model": name, "test_experiment": f.test_experiment,
                "exp_id": df["exp_id"].to_numpy()[f.test_idx],
                "welding_run_id": df["welding_run_id"].to_numpy()[f.test_idx],
                "y_true": y_te, "y_pred": pred,
            }))
            if keep_models:
                fitted[(name, f.test_experiment)] = model
            if verbose:
                print(f"  {name:20s} | held-out exp {f.test_experiment} | train {len(y_tr):7,d} | "
                      f"test {len(y_te):6,d} | acc {m['accuracy']:.3f} | P {m['precision']:.3f} | "
                      f"R {m['recall']:.3f} | F1 {m['f1']:.3f} | {time.time() - t0:5.1f}s", flush=True)

    fold_metrics = pd.DataFrame(fold_rows)
    oof = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()
    return {"folds": folds, "split_table": split_table, "fold_metrics": fold_metrics,
            "oof": oof, "aggregate": aggregate(fold_metrics, oof), "failures": failures,
            "models": fitted}


def aggregate(fold_metrics: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if oof.empty:
        return pd.DataFrame()
    keys = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "f1_macro"]
    for name, g in oof.groupby("model", sort=False):
        pooled = score(g["y_true"], g["y_pred"])
        fm = fold_metrics[fold_metrics["model"] == name]
        row = {"model": name, "n_folds": len(fm), "n_oof_predictions": len(g)}
        row.update({f"pooled_{k}": pooled[k] for k in keys})
        row.update({k: pooled[k] for k in ("tn_bad_as_bad", "fp_bad_as_good", "fn_good_as_bad", "tp_good_as_good")})
        row.update({f"mean_{k}": fm[k].mean() for k in keys})
        row.update({f"std_{k}": fm[k].std(ddof=0) for k in keys})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- reporting
def confusion_tables(fold_metrics: pd.DataFrame, aggregate_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    long, js = [], {"order": "rows=actual [bad(0), good(1)], cols=predicted [bad(0), good(1)]", "matrices": {}}
    src = [(r["model"], str(r["test_experiment"]), r) for _, r in fold_metrics.iterrows()]
    src += [(r["model"], "pooled_out_of_fold", r) for _, r in aggregate_df.iterrows()]
    for model, fold, r in src:
        cm = [[int(r["tn_bad_as_bad"]), int(r["fp_bad_as_good"])],
              [int(r["fn_good_as_bad"]), int(r["tp_good_as_good"])]]
        js["matrices"].setdefault(model, {})[fold] = cm
        for i, a in enumerate(("bad", "good")):
            for j, p in enumerate(("bad", "good")):
                long.append({"model": model, "test_experiment": fold, "actual": a, "predicted": p,
                             "count": cm[i][j]})
    return pd.DataFrame(long), js


def format_report(dist, split_table, fold_metrics, agg, failures, runtime) -> str:
    L = ["WeldSense-ML — REAL DATA BASELINES: LEAVE-ONE-EXPERIMENT-OUT EVALUATION",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
         "Data: REAL welding features (data/processed/real_features.parquet). Not synthetic.",
         "",
         "PROTOCOL",
         "  - One fold per experiment; the held-out experiment never contributes training rows.",
         "  - Supervised fit/score uses labels 0 (bad) and 1 (good) only; label -1 rows are excluded.",
         "  - Model inputs: 14 signal features. exp_id, welding_run_id and label are NOT features.",
         "  - Preprocessing (StandardScaler for LR) is inside the Pipeline, fitted on the training fold only.",
         "  - class_weight='balanced' for both models; fixed hyperparameters, no tuning on test data.",
         "  - Positive class for precision/recall/F1 = BAD (label 0).",
         "  - Confusion matrix: rows = actual [bad, good], cols = predicted [bad, good].",
         "",
         "EXPERIMENT DISTRIBUTION",
         dist.to_string(index=False),
         "",
         "FOLD VALIDATION (leakage checks passed: no experiment/row overlap, no -1 in train/test,",
         "each experiment held out exactly once)",
         split_table.to_string(index=False),
         "",
         "PER-FOLD METRICS"]
    cols = ["model", "test_experiment", "n_train", "n_test", "accuracy", "precision", "recall", "f1",
            "balanced_accuracy", "f1_macro"]
    L.append(fold_metrics[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    L += ["", "CONFUSION MATRICES (rows actual [bad, good]; cols predicted [bad, good])"]
    for _, r in fold_metrics.iterrows():
        L.append(f"  {r['model']:20s} exp {r['test_experiment']}: "
                 f"[[{r['tn_bad_as_bad']:6d} {r['fp_bad_as_good']:6d}] [{r['fn_good_as_bad']:6d} {r['tp_good_as_good']:6d}]]")
    L += ["", "AGGREGATE (pooled = all out-of-fold predictions together; mean/std = across folds)"]
    for _, r in agg.iterrows():
        L.append(f"  {r['model']}  ({int(r['n_folds'])} folds, {int(r['n_oof_predictions']):,} OOF predictions)")
        for k in ("accuracy", "precision", "recall", "f1", "balanced_accuracy", "f1_macro"):
            L.append(f"    {k:18s} pooled {r[f'pooled_{k}']:.4f} | fold mean {r[f'mean_{k}']:.4f} "
                     f"± {r[f'std_{k}']:.4f}")
        L.append(f"    pooled confusion: [[{r['tn_bad_as_bad']} {r['fp_bad_as_good']}] "
                 f"[{r['fn_good_as_bad']} {r['tp_good_as_good']}]]")
    L += ["", "FAILED / SKIPPED FOLDS", "  " + ("\n  ".join(failures) if failures else "none"),
          "", "CAVEATS",
          "  - Each row is a 2 ms window; metrics are per window, not per weld/run.",
          "  - Only 4 experiments -> 4 folds; fold-to-fold variation is a key signal of generalisation.",
          "  - Class balance differs between experiments, so accuracy alone can mislead; see balanced accuracy.",
          "  - Baselines with simple statistical features only; no hyperparameter tuning was done.",
          "", f"Runtime: {runtime:.1f} s"]
    return "\n".join(L) + "\n"


def save_results(res: dict, dist: pd.DataFrame, out_dir: Path, runtime: float) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    res["fold_metrics"].to_csv(out_dir / "fold_metrics.csv", index=False)
    res["aggregate"].to_csv(out_dir / "aggregate_metrics.csv", index=False)
    dist.to_csv(out_dir / "experiment_distribution.csv", index=False)
    res["split_table"].to_csv(out_dir / "fold_splits.csv", index=False)
    cm_long, cm_json = confusion_tables(res["fold_metrics"], res["aggregate"])
    cm_long.to_csv(out_dir / "confusion_matrices.csv", index=False)
    (out_dir / "confusion_matrices.json").write_text(json.dumps(cm_json, indent=2))
    if not res["oof"].empty:
        res["oof"].to_parquet(out_dir / "oof_predictions.parquet", index=False)
    report = format_report(dist, res["split_table"], res["fold_metrics"], res["aggregate"],
                           res["failures"], runtime)
    (out_dir / "evaluation_report.txt").write_text(report, encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Leave-one-experiment-out baselines on real features.")
    ap.add_argument("--input", type=Path, default=config.REAL_FEATURES_PATH)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (a.output_dir / "evaluation_report.txt").exists() and not a.overwrite:
        raise FileExistsError(f"{a.output_dir} already has results; pass --overwrite")

    t0 = time.time()
    df = load_features(a.input)
    dist = experiment_distribution(df)
    print("Experiment distribution:\n" + dist.to_string(index=False) + "\n")
    split_table = validate_folds(df, loeo_folds(df))
    print("Fold validation (leakage checks passed):\n" + split_table.to_string(index=False) + "\n")
    if not split_table["valid"].all():
        print("WARNING: some folds are invalid and will be skipped (reported).")

    res = run_loeo(df)
    report = save_results(res, dist, a.output_dir, time.time() - t0)
    print("\n" + report)
    print(f"Results saved to {a.output_dir}")


if __name__ == "__main__":
    main()
