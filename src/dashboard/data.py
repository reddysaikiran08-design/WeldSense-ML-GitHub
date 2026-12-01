"""Loaders for the real-data dashboard.

Everything shown on the real-data pages is read from saved files (processed Parquet data and saved
experiment outputs). Nothing here trains a model, recomputes an experiment or writes to results/.
Functions are plain pandas so they can be unit-tested without Streamlit; app.py adds caching.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config

R = config.RESULTS_DIR
P = config.PROCESSED_DATA_DIR

SOURCES: dict[str, Path] = {
    # processed data
    "features_14": P / "real_features.parquet",
    "features_32": P / "real_advanced_features.parquet",
    "blocks": P / "real_multiwindow_features.parquet",
    "raw_csv": config.REAL_CSV_PATH,
    # supervised baselines (window level)
    "fold_splits": R / "real_data_baselines" / "fold_splits.csv",
    "feat_fold": R / "real_data_advanced_features" / "fold_metrics.csv",
    "feat_agg": R / "real_data_advanced_features" / "aggregate_metrics.csv",
    "rf_importance": R / "real_data_advanced_features" / "rf_feature_importance.csv",
    # run level (14-feature models)
    "heldout_preds": R / "real_data_run_level" / "heldout_window_predictions_all.parquet",
    "run_metrics": R / "real_data_run_level" / "run_level_metrics.csv",
    "segment_metrics": R / "real_data_run_level" / "segment_level_metrics.csv",
    "run_summary": R / "real_data_run_level" / "run_summary.csv",
    # within run (14 vs 46 features)
    "within_runs": R / "real_data_advanced_features" / "within_run_discrimination.csv",
    "within_summary": R / "real_data_advanced_features" / "within_run_summary.csv",
    "within_paired": R / "real_data_advanced_features" / "within_run_paired_change.csv",
    # multi-window (block level)
    "mw_fold": R / "real_data_multiwindow" / "fold_metrics.csv",
    "mw_agg": R / "real_data_multiwindow" / "aggregate_metrics.csv",
    "mw_within_summary": R / "real_data_multiwindow" / "within_run_summary.csv",
    "mw_paired": R / "real_data_multiwindow" / "within_run_paired_change.csv",
    # semi-supervised (window level)
    "ss_compare": R / "real_data_semi_supervised" / "supervised_vs_self_training.csv",
    "ss_fold": R / "real_data_semi_supervised" / "fold_metrics.csv",
    "ss_agg": R / "real_data_semi_supervised" / "aggregate_metrics.csv",
    "ss_pseudo": R / "real_data_semi_supervised" / "pseudo_label_summary.csv",
    "ss_within_summary": R / "real_data_semi_supervised" / "within_run_summary.csv",
    # final demo model (trained on all labelled windows; demonstration only, never used for metrics)
    "final_model": R / "real_data_models" / "final_lr_46.joblib",
    "heldout_lr46": R / "real_data_models" / "heldout_lr46_window_predictions.parquet",
    # synthetic prototype (kept separate)
    "synthetic_metrics": config.METRICS_PATH,
}

FEATURE_SET_NAMES = {"original_14": "14 features", "original_plus_advanced": "46 features"}
BLOCK_APPROACH_NAMES = {
    "row_original_14": "2 ms rows, 14 features → blocks",
    "row_plus_advanced": "2 ms rows, 46 features → blocks",
    "block_multiwindow_46": "20 ms block model, 46 features",
}
MODELS = ["Logistic Regression", "Random Forest"]
LABEL_NAMES = config.REAL_LABEL_NAMES        # {-1: Unlabelled, 0: Bad, 1: Good}
REAL_MODEL_DIR = R / "real_data_models"      # where a saved real-data model would have to live


class DashboardDataError(RuntimeError):
    """A required saved file is missing or unreadable."""


def path(key: str) -> Path:
    return SOURCES[key]


def source_status() -> pd.DataFrame:
    rows = [{"key": k, "file": str(p.relative_to(config.PROJECT_ROOT)), "found": p.exists()}
            for k, p in SOURCES.items()]
    return pd.DataFrame(rows)


def read_csv(key: str) -> pd.DataFrame:
    p = SOURCES[key]
    if not p.exists():
        raise DashboardDataError(f"Missing saved file: {p.relative_to(config.PROJECT_ROOT)}")
    try:
        return pd.read_csv(p)
    except Exception as exc:                       # pragma: no cover - corrupt file
        raise DashboardDataError(f"Could not read {p.name}: {exc}") from exc


def read_parquet(key: str, columns: list[str] | None = None) -> pd.DataFrame:
    p = SOURCES[key]
    if not p.exists():
        raise DashboardDataError(f"Missing saved file: {p.relative_to(config.PROJECT_ROOT)}")
    try:
        return pd.read_parquet(p, columns=columns)
    except Exception as exc:                       # pragma: no cover
        raise DashboardDataError(f"Could not read {p.name}: {exc}") from exc


# --------------------------------------------------------------------------- dataset
def window_index() -> pd.DataFrame:
    """Metadata of every window, in CSV row order: row, label, exp_id, welding_run_id, pos_in_run."""
    df = read_parquet("features_14", ["label", "exp_id", "welding_run_id"]).reset_index(drop=True)
    df.insert(0, "row", np.arange(len(df), dtype=np.int64))
    df["pos_in_run"] = df.groupby(["exp_id", "welding_run_id"], sort=False).cumcount()
    return df


def parquet_sample_rate() -> int:
    meta = pq.read_schema(SOURCES["features_14"]).metadata or {}
    return int(meta.get(b"sample_rate_hz", config.REAL_SAMPLE_RATE_HZ))


def run_composition(idx: pd.DataFrame) -> pd.DataFrame:
    """Per run: label composition (mixed / all_bad / all_good / unlabelled_only)."""
    g = idx.groupby(["exp_id", "welding_run_id"]).label
    agg = pd.DataFrame({"windows": g.size(), "bad": g.apply(lambda s: int((s == 0).sum())),
                        "good": g.apply(lambda s: int((s == 1).sum()))}).reset_index()
    agg["composition"] = np.select(
        [(agg.bad > 0) & (agg.good > 0), agg.bad > 0, agg.good > 0],
        ["Mixed (bad and good)", "All labelled bad", "All labelled good"], "Unlabelled only")
    return agg


def dataset_overview(idx: pd.DataFrame) -> dict:
    counts = idx.label.value_counts()
    fs = parquet_sample_rate()
    return {
        "total": int(len(idx)),
        "unlabelled": int(counts.get(-1, 0)), "bad": int(counts.get(0, 0)), "good": int(counts.get(1, 0)),
        "labelled": int(counts.get(0, 0) + counts.get(1, 0)),
        "experiments": int(idx.exp_id.nunique()),
        "runs": int(idx.groupby(["exp_id", "welding_run_id"]).ngroups),
        "sample_rate_hz": fs,
        "samples_per_window": config.REAL_SAMPLES_PER_SIGNAL,
        "window_ms": config.REAL_SAMPLES_PER_SIGNAL / fs * 1000,
    }


def per_experiment_labels(idx: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(idx.exp_id, idx.label).rename(columns=LABEL_NAMES)
    t = t.reindex(columns=["Unlabelled", "Bad", "Good"], fill_value=0)
    t["Total"] = t.sum(axis=1)
    t["Bad share of labelled"] = t["Bad"] / (t["Bad"] + t["Good"])
    t["Runs"] = idx.groupby("exp_id").welding_run_id.nunique()
    return t


def window_features(row: int, f14: pd.DataFrame, f32: pd.DataFrame) -> pd.DataFrame:
    a = f14.iloc[row].drop(["label", "exp_id", "welding_run_id"])
    b = f32.iloc[row].drop(["source_row", "label", "exp_id", "welding_run_id"])
    if int(f32.iloc[row]["source_row"]) != row:
        raise DashboardDataError(f"Advanced-feature row order mismatch at row {row}.")
    out = pd.concat([a.rename("value").to_frame().assign(group="Statistical (14)"),
                     b.rename("value").to_frame().assign(group="Advanced (32)")])
    out.index.name = "feature"
    return out.reset_index()[["group", "feature", "value"]]


# --------------------------------------------------------------------------- supervised (window level)
def supervised_aggregate() -> pd.DataFrame:
    df = read_csv("feat_agg")
    df["features"] = df.feature_set.map(FEATURE_SET_NAMES)
    return df


def supervised_folds() -> pd.DataFrame:
    df = read_csv("feat_fold")
    df["features"] = df.feature_set.map(FEATURE_SET_NAMES)
    return df


def confusion(df_rows: pd.DataFrame) -> np.ndarray:
    """2x2 [[bad->bad, bad->good], [good->bad, good->good]] summed over the given fold rows."""
    s = df_rows[["tn_bad_as_bad", "fp_bad_as_good", "fn_good_as_bad", "tp_good_as_good"]].sum()
    return np.array([[s.tn_bad_as_bad, s.fp_bad_as_good], [s.fn_good_as_bad, s.tp_good_as_good]], dtype=np.int64)


# --------------------------------------------------------------------------- semi-supervised
def fraction_label(frac: float) -> str:
    return f"{int(round(frac * 100))}%"


def ss_compare() -> pd.DataFrame:
    df = read_csv("ss_compare")
    df["fraction_pct"] = df.fraction.str.replace("pct", "", regex=False).astype(int)
    return df.sort_values("fraction_pct")


def ss_folds() -> pd.DataFrame:
    df = read_csv("ss_fold")
    df["fraction"] = df.labelled_fraction.map(fraction_label)
    return df


def ss_fold_deltas() -> pd.DataFrame:
    """Per held-out experiment: self-training minus supervised balanced accuracy and F1."""
    df = ss_folds()
    keys = ["labelled_fraction", "fraction", "test_experiment"]
    w = df.pivot_table(index=keys, columns="method", values=["balanced_accuracy", "f1"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["delta_balanced_accuracy"] = w.balanced_accuracy_self_training - w.balanced_accuracy_supervised
    w["delta_f1"] = w.f1_self_training - w.f1_supervised
    return w.sort_values(keys)


def ss_pseudo() -> pd.DataFrame:
    df = read_csv("ss_pseudo")
    df["fraction"] = df.labelled_fraction.map(fraction_label)
    return df


def ss_aggregate() -> pd.DataFrame:
    df = read_csv("ss_agg")
    parts = df.arm.str.extract(r"^(supervised|self_training)_(\d+)pct$")
    df["method"] = parts[0].map({"supervised": "Supervised", "self_training": "Self-training"})
    df["fraction_pct"] = parts[1].astype(int)
    return df.sort_values(["fraction_pct", "method"], ascending=[True, False])


# --------------------------------------------------------------------------- run level / multi-window
def run_summary() -> pd.DataFrame:
    return read_csv("run_summary")


def prediction_concentration(rs: pd.DataFrame) -> pd.DataFrame:
    lab = rs[rs.labelled_windows > 0]
    out = lab.groupby("model").predicted_bad_pct_labelled.apply(
        lambda s: 100 * ((s < 5) | (s > 95)).mean()).rename("pct_runs_concentrated")
    return out.reset_index()


def within_runs() -> pd.DataFrame:
    df = read_csv("within_runs")
    df["features"] = df.feature_set.map(FEATURE_SET_NAMES)
    return df


def heldout_predictions() -> pd.DataFrame:
    return read_parquet("heldout_preds")


def combined_features() -> pd.DataFrame:
    """14 + 32 saved features per window, aligned in CSV row order (row i == CSV data row i)."""
    from src.advanced_evaluation import combine
    return combine(read_parquet("features_14"), read_parquet("features_32"))


def heldout_lr46() -> pd.DataFrame:
    """Saved LOEO prediction of the 46-feature LR for every window (one row per CSV row, in order)."""
    df = read_parquet("heldout_lr46")
    if not np.array_equal(df.row.to_numpy(), np.arange(len(df))):
        raise DashboardDataError("Held-out 46-feature predictions are not in CSV row order.")
    return df


def headline_results() -> dict:
    """The headline numbers shown on the Overview page, read from the saved result files."""
    agg = supervised_aggregate().set_index(["features", "model"]).pooled_balanced_accuracy
    cmp = ss_compare()
    return {"lr46": float(agg[("46 features", "Logistic Regression")]),
            "rf46": float(agg[("46 features", "Random Forest")]),
            "lr14": float(agg[("14 features", "Logistic Regression")]),
            "rf14": float(agg[("14 features", "Random Forest")]),
            "ss_delta_min": float(cmp.pooled_balanced_accuracy_delta.min()),
            "ss_delta_max": float(cmp.pooled_balanced_accuracy_delta.max())}


def heldout_prediction_problem(preds: pd.DataFrame, meta) -> str | None:
    """Integrity check for the saved predictions of ONE window before they are displayed.

    `preds` = rows of the held-out prediction file with row == the selected CSV row; `meta` = that
    window's metadata (label, exp_id, welding_run_id). Returns a description of the problem, or None.
    """
    if preds.empty:
        return "no saved prediction for this row"
    if preds.model.duplicated().any():
        return "more than one saved prediction per model"
    bad = preds[(preds.exp_id != meta["exp_id"]) | (preds.welding_run_id != meta["welding_run_id"])
                | (preds.label != meta["label"])]
    if len(bad):
        return "experiment, run or label of the saved prediction differs from the selected window"
    if (preds.test_experiment != meta["exp_id"]).any():
        return "prediction does not come from the fold that held out this window's experiment"
    if not preds.y_pred.isin([0, 1]).all() or not preds.p_bad.between(0, 1).all():
        return "unexpected prediction values"
    return None


def block_aggregate() -> pd.DataFrame:
    df = read_csv("mw_agg")
    df["approach_name"] = df.approach.map(BLOCK_APPROACH_NAMES)
    return df


def block_folds() -> pd.DataFrame:
    df = read_csv("mw_fold")
    df["approach_name"] = df.approach.map(BLOCK_APPROACH_NAMES)
    return df


def block_label_status() -> pd.DataFrame:
    b = read_parquet("blocks", ["exp_id", "label_status"])
    t = pd.crosstab(b.exp_id, b.label_status).reindex(columns=["bad", "good", "mixed", "unlabelled"], fill_value=0)
    t.columns = ["Bad", "Good", "Mixed", "Unlabelled"]
    t.index = [f"Exp {e}" for e in t.index]
    t.loc["All experiments"] = t.sum()
    t.index.name = "Blocks"
    return t


# --------------------------------------------------------------------------- model artifacts
def real_model_artifact_status() -> dict:
    """Is there a saved model trained on the REAL data with its preprocessing pipeline?

    The only saved models (results/models/) belong to the synthetic prototype: their metadata file
    declares data_source=SYNTHETIC, their features differ (signal energy instead of median) and their
    label encoding is reversed (0=Good, 1=Bad). They must never be applied to real windows.
    """
    real = sorted(REAL_MODEL_DIR.glob("*.joblib")) if REAL_MODEL_DIR.exists() else []
    synthetic_source = None
    if config.METRICS_PATH.exists():
        try:
            synthetic_source = json.loads(config.METRICS_PATH.read_text(encoding="utf-8")).get("data_source")
        except (json.JSONDecodeError, OSError):
            synthetic_source = "unreadable"
    synthetic_files = sorted(p.name for p in config.MODELS_DIR.glob("*.joblib")) if config.MODELS_DIR.exists() else []
    return {"real_artifacts": [p.name for p in real], "available": bool(real),
            "synthetic_artifacts": synthetic_files, "synthetic_declared_source": synthetic_source}
