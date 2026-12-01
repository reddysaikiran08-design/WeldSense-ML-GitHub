"""Model definitions, training, evaluation, persistence and prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config

MODEL_NAMES = ("Logistic Regression", "Random Forest")


def build_models(seed: int = config.RANDOM_SEED) -> dict:
    return {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=seed))]
        ),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
    }


def evaluate(y_true, y_pred) -> dict:
    """Metrics with Bad (label 1) as the positive class."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        # rows = actual [Good, Bad], cols = predicted [Good, Bad]
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def train_and_evaluate(
    X: pd.DataFrame, y: np.ndarray, test_size: float = config.TEST_SIZE, seed: int = config.RANDOM_SEED
) -> tuple[dict, dict]:
    """Train all models on a stratified split. Returns (fitted_models, report)."""
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    models = build_models(seed)
    report = {
        "data_source": "SYNTHETIC",
        "disclaimer": config.SYNTHETIC_DISCLAIMER,
        "positive_class": "Bad",
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "feature_columns": list(X.columns),
        "test_indices": test_idx.tolist(),
        "models": {},
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        report["models"][name] = evaluate(y_test, model.predict(X_test))

    rf = models["Random Forest"]
    report["models"]["Random Forest"]["feature_importance"] = dict(
        zip(X.columns, map(float, rf.feature_importances_))
    )
    lr = models["Logistic Regression"].named_steps["clf"]
    report["models"]["Logistic Regression"]["coefficients"] = dict(zip(X.columns, map(float, lr.coef_[0])))
    return models, report


def _model_path(name: str, models_dir: Path) -> Path:
    return models_dir / (name.lower().replace(" ", "_") + ".joblib")


def save_artifacts(models: dict, report: dict, models_dir: Path = config.MODELS_DIR,
                   metrics_path: Path = config.METRICS_PATH) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, _model_path(name, models_dir))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2))


def artifacts_exist(models_dir: Path = config.MODELS_DIR, metrics_path: Path = config.METRICS_PATH) -> bool:
    return metrics_path.exists() and all(_model_path(n, models_dir).exists() for n in MODEL_NAMES)


def load_artifacts(models_dir: Path = config.MODELS_DIR, metrics_path: Path = config.METRICS_PATH) -> tuple[dict, dict]:
    models = {name: joblib.load(_model_path(name, models_dir)) for name in MODEL_NAMES}
    report = json.loads(metrics_path.read_text())
    return models, report


def predict(models: dict, features: pd.DataFrame) -> pd.DataFrame:
    """Predict Good/Bad with each model. Returns one row per model (for a single weld)."""
    rows = []
    for name, model in models.items():
        proba_bad = float(model.predict_proba(features)[0, 1])
        rows.append({
            "model": name,
            "prediction": config.LABEL_NAMES[int(proba_bad >= 0.5)],
            "p_bad": proba_bad,
        })
    return pd.DataFrame(rows)
