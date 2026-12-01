"""Final 46-feature Logistic Regression for the interactive demo (REAL data).

What this does
  * Trains the primary baseline pipeline -- src.evaluation.build_models()["Logistic Regression"]
    (StandardScaler + LogisticRegression, class_weight="balanced", seed 42) -- on ALL labelled
    windows (labels 0/1) of all four experiments, using the 46 saved features
    (src.advanced_evaluation.FEATURE_SETS["original_plus_advanced"]). Scaler and model are saved
    together as one sklearn Pipeline in results/real_data_models/final_lr_46.joblib.
  * Saves, per window, the held-out prediction of the SAME pipeline from the existing
    Leave-One-Experiment-Out folds (via src.advanced_evaluation.evaluate_feature_set) and checks
    that these reproduce results/real_data_advanced_features/fold_metrics.csv exactly.

What this does NOT do
  * The final model is a demonstration artifact. It is never used to compute, replace or
    "improve" any evaluation metric: it has seen every labelled window, so its predictions on
    labelled windows are in-sample. The performance estimate remains the LOEO result.
  * Label -1 windows are never used for fitting.

Feature computation for a single raw window (`features_for_window`) calls exactly the functions
used to build the processed Parquet files: src.extract_real_features.compute_feature_table and
src.advanced_features.compute_advanced_features.

Usage:
    python -m src.final_model            # refuses to overwrite
    python -m src.final_model --overwrite
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src import config
from src.advanced_evaluation import FEATURE_SETS, NON_FEATURES, evaluate_feature_set, load_combined
from src.advanced_features import assert_finite, compute_advanced_features
from src.evaluation import POS_LABEL, build_models
from src.extract_real_features import compute_feature_table

MODEL_DIR = config.RESULTS_DIR / "real_data_models"
MODEL_PATH = MODEL_DIR / "final_lr_46.joblib"
CARD_PATH = MODEL_DIR / "final_lr_46_model_card.json"
HELDOUT_PATH = MODEL_DIR / "heldout_lr46_window_predictions.parquet"
REPORT_PATH = MODEL_DIR / "training_report.txt"
SAVED_FOLD_METRICS = config.RESULTS_DIR / "real_data_advanced_features" / "fold_metrics.csv"

MODEL_NAME = "Logistic Regression"
FEATURE_SET = "original_plus_advanced"
FEATURES: list[str] = list(FEATURE_SETS[FEATURE_SET])          # 14 statistical + 32 advanced
LABEL_NAMES = {0: "Bad", 1: "Good"}
ARTIFACT_VERSION = 1
REQUIRED_KEYS = {"pipeline", "feature_columns", "classes", "label_names", "positive_label", "artifact_version",
                 "sklearn_version", "training"}


class ModelArtifactError(RuntimeError):
    """The saved model artifact is missing, incomplete or inconsistent."""


# --------------------------------------------------------------------------- features
def features_for_window(current, voltage) -> pd.DataFrame:
    """46 features of ONE 2 ms window (200 current + 200 voltage samples), in model input order.

    Uses the same functions that produced data/processed/real_features.parquet and
    real_advanced_features.parquet.
    """
    cur = np.asarray(current, dtype=np.float64).reshape(1, -1)
    vol = np.asarray(voltage, dtype=np.float64).reshape(1, -1)
    if cur.shape != (1, config.REAL_SAMPLES_PER_SIGNAL) or vol.shape != cur.shape:
        raise ValueError(f"expected {config.REAL_SAMPLES_PER_SIGNAL} current and voltage samples, "
                         f"got {cur.shape[1]} and {vol.shape[1]}")
    feats = pd.concat([compute_feature_table(cur, vol), compute_advanced_features(cur, vol)], axis=1)
    assert_finite(feats, "window features")
    return feats[FEATURES]


def feature_consistency(computed: pd.DataFrame, saved: pd.Series | pd.DataFrame,
                        rtol: float = 1e-7, atol: float = 1e-9) -> dict:
    """Compare features computed from the raw window with the saved processed values."""
    a = computed[FEATURES].to_numpy(dtype=np.float64).ravel()
    s = saved[FEATURES] if isinstance(saved, pd.Series) else saved[FEATURES].iloc[0]
    b = s.to_numpy(dtype=np.float64)
    diff = np.abs(a - b)
    close = np.isclose(a, b, rtol=rtol, atol=atol)
    return {"match": bool(close.all()), "max_abs_diff": float(diff.max()),
            "mismatched": [f for f, ok in zip(FEATURES, close) if not ok]}


# --------------------------------------------------------------------------- training
def labelled_training_set(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    if set(FEATURES) & NON_FEATURES:
        raise ValueError("metadata columns must not be features")
    lab = df["label"].isin([0, 1]).to_numpy()
    X = df.loc[lab, FEATURES]
    assert_finite(X, "training features")
    return X, df.loc[lab, "label"].to_numpy().astype(int)


def train_final(df: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Fit the baseline LR pipeline on every labelled window (labels 0/1 only)."""
    X, y = labelled_training_set(df)
    model = clone(build_models()[MODEL_NAME])
    model.fit(X, y)
    exp = df.loc[df["label"].isin([0, 1]), "exp_id"]
    info = {"labelled_windows": int(len(y)), "bad_windows": int((y == 0).sum()), "good_windows": int((y == 1).sum()),
            "unlabelled_windows_excluded": int((df["label"] == -1).sum()),
            "experiments": sorted(int(e) for e in exp.unique()),
            "runs": int(df.loc[df["label"].isin([0, 1])].groupby(["exp_id", "welding_run_id"]).ngroups)}
    return model, info


def make_artifact(model: Pipeline, training: dict) -> dict:
    return {"pipeline": model, "feature_columns": list(FEATURES), "classes": [int(c) for c in model.classes_],
            "label_names": dict(LABEL_NAMES), "positive_label": POS_LABEL, "artifact_version": ARTIFACT_VERSION,
            "sklearn_version": sklearn.__version__, "training": training,
            "purpose": "Interactive prediction on recorded welding data (demonstration only). "
                       "Trained on ALL labelled windows; NOT used for any evaluation metric."}


def validate_artifact(art: dict) -> dict:
    if not isinstance(art, dict) or not REQUIRED_KEYS <= set(art):
        raise ModelArtifactError("model artifact is missing required fields")
    if art["feature_columns"] != FEATURES:
        raise ModelArtifactError("model artifact feature list differs from the 46-feature evaluation set")
    pipe = art["pipeline"]
    if not isinstance(pipe, Pipeline) or [n for n, _ in pipe.steps] != ["scaler", "clf"]:
        raise ModelArtifactError("model artifact is not the StandardScaler + LogisticRegression pipeline")
    if [int(c) for c in pipe.classes_] != [0, 1] or art["classes"] != [0, 1]:
        raise ModelArtifactError("model classes must be [0 (bad), 1 (good)]")
    if getattr(pipe.named_steps["scaler"], "n_features_in_", None) != len(FEATURES):
        raise ModelArtifactError("scaler was fitted on a different number of features")
    return art


def save_artifact(art: dict, path: Path = MODEL_PATH) -> None:
    validate_artifact(art)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, path)


def load_artifact(path: Path = MODEL_PATH) -> dict:
    """Load and validate the saved model (a project-generated, trusted joblib file)."""
    path = Path(path)
    if not path.exists():
        raise ModelArtifactError(f"Saved model not found ({path.name}). Create it with: python -m src.final_model")
    try:
        art = joblib.load(path)
    except Exception as exc:                                  # pragma: no cover - corrupt file
        raise ModelArtifactError(f"Could not load {path.name}: {exc}") from exc
    return validate_artifact(art)


# --------------------------------------------------------------------------- prediction
def predict(art: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Predicted label (0 bad / 1 good) and class probabilities for each row of X."""
    pipe = art["pipeline"]
    proba = pipe.predict_proba(X[art["feature_columns"]])
    classes = [int(c) for c in pipe.classes_]
    p_bad, p_good = proba[:, classes.index(0)], proba[:, classes.index(1)]
    pred = pipe.predict(X[art["feature_columns"]]).astype(int)
    return pd.DataFrame({"predicted_label": pred, "predicted_name": [LABEL_NAMES[p] for p in pred],
                         "p_bad": p_bad, "p_good": p_good}, index=X.index)


def verification_status(actual_label: int, predicted_label: int) -> str:
    """'unverifiable' for unlabelled windows (-1); otherwise 'agrees' / 'disagrees'."""
    actual_label = int(actual_label)
    if actual_label == -1:
        return "unverifiable"
    if actual_label not in (0, 1):
        raise ValueError(f"unexpected label {actual_label}")
    return "agrees" if int(predicted_label) == actual_label else "disagrees"


# --------------------------------------------------------------------------- held-out reference
def heldout_lr46(df: pd.DataFrame, verbose: bool = True) -> dict:
    """Existing LOEO protocol, LR only, 46 features (identical folds/model/seed as the saved results)."""
    return evaluate_feature_set(df, FEATURES, model_factory=lambda: {MODEL_NAME: build_models()[MODEL_NAME]},
                                verbose=verbose, label=FEATURE_SET)


def compare_with_saved(fm: pd.DataFrame, saved_path: Path = SAVED_FOLD_METRICS) -> tuple[bool, float]:
    saved = pd.read_csv(saved_path)
    saved = saved[(saved.feature_set == FEATURE_SET) & (saved.model == MODEL_NAME)].sort_values("test_experiment")
    new = fm.sort_values("test_experiment")
    cols = ["n_train", "n_test", "accuracy", "precision", "recall", "f1", "balanced_accuracy",
            "tn_bad_as_bad", "fp_bad_as_good", "fn_good_as_bad", "tp_good_as_good"]
    if len(saved) != len(new):
        return False, float("inf")
    d = np.abs(saved[cols].to_numpy(float) - new[cols].to_numpy(float)).max()
    return bool(d <= 1e-12), float(d)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Train and save the final 46-feature LR demo model.")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    for p in (MODEL_PATH, HELDOUT_PATH):
        if p.exists() and not a.overwrite:
            raise FileExistsError(f"{p} exists; pass --overwrite")
    t0 = time.time()
    df = load_combined()
    print(f"Loaded {len(df):,} windows (14 + 32 features aligned).")

    print("Held-out reference: existing LOEO folds, LR, 46 features ...")
    res = heldout_lr46(df)
    same, max_diff = compare_with_saved(res["fold_metrics"])
    if not same:
        raise RuntimeError(f"held-out LR-46 does not reproduce {SAVED_FOLD_METRICS.name} (max diff {max_diff})")
    win = res["window_predictions"][["row", "test_experiment", "exp_id", "welding_run_id", "label", "y_pred",
                                     "p_bad"]].sort_values("row").reset_index(drop=True)
    agg = res["aggregate"].iloc[0]

    print("Training final model on all labelled windows ...")
    model, info = train_final(df)
    art = make_artifact(model, info)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_artifact(art)
    win.to_parquet(HELDOUT_PATH, index=False)
    reloaded = load_artifact()                                   # round-trip check
    sample = df[FEATURES].iloc[:: max(1, len(df) // 1000)]
    np.testing.assert_allclose(predict(reloaded, sample).p_bad, model.predict_proba(sample)[:, 0])

    card = {"artifact": MODEL_PATH.name, "artifact_version": ARTIFACT_VERSION, "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            "pipeline": "StandardScaler -> LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)",
            "feature_set": FEATURE_SET, "n_features": len(FEATURES), "feature_columns": FEATURES,
            "label_encoding": {"0": "Bad", "1": "Good", "-1": "Unlabelled (never used for fitting)"},
            "positive_class": "Bad (0)", "training": info, "sklearn_version": sklearn.__version__,
            "intended_use": "Interactive prediction on recorded welding data (dashboard demonstration).",
            "not_for": ["computing or replacing evaluation metrics (it has seen every labelled window)",
                        "live machine prediction or quality decisions"],
            "performance_estimate": {"source": "results/real_data_advanced_features/aggregate_metrics.csv (LOEO)",
                                     "pooled_balanced_accuracy": float(agg.pooled_balanced_accuracy)},
            "heldout_predictions": HELDOUT_PATH.name}
    CARD_PATH.write_text(json.dumps(card, indent=2), encoding="utf-8")

    report = "\n".join([
        "WeldSense-ML — FINAL DEMO MODEL (REAL DATA)",
        f"Generated: {card['created']}",
        "",
        f"Pipeline: {card['pipeline']}",
        f"Features: {len(FEATURES)} (original 14 + advanced 32), same columns as the LOEO evaluation",
        f"Trained on: {info['labelled_windows']:,} labelled windows ({info['bad_windows']:,} bad, "
        f"{info['good_windows']:,} good) from experiments {info['experiments']} and {info['runs']} runs",
        f"Unlabelled windows excluded from fitting: {info['unlabelled_windows_excluded']:,}",
        "",
        "This model has seen every labelled window. It is used ONLY for the dashboard's interactive",
        "prediction on recorded data and is NOT a performance estimate. No metric was computed with it.",
        "",
        "Held-out reference (existing LOEO folds, same pipeline, saved per window):",
        f"  reproduces {SAVED_FOLD_METRICS.relative_to(config.PROJECT_ROOT)} "
        f"(LR, 46 features): {'IDENTICAL' if same else 'DIFFERENT'} (max abs diff {max_diff:.1e})",
        f"  pooled balanced accuracy (unchanged LOEO result): {agg.pooled_balanced_accuracy:.4f}",
        "",
        f"Artifact round-trip (save -> load -> predict) check: PASSED",
        f"Files: {MODEL_PATH.name}, {CARD_PATH.name}, {HELDOUT_PATH.name}",
        f"Runtime: {time.time() - t0:.1f} s",
    ]) + "\n"
    REPORT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
