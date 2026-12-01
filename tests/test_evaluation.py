"""Tests for leave-one-experiment-out evaluation (small in-memory data, never the real file).

Run: python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import (  # noqa: E402
    build_models, experiment_distribution, feature_matrix, loeo_folds, run_loeo, validate_folds,
)
from src.extract_real_features import FEATURE_COLUMNS, METADATA_COLS  # noqa: E402


def make_df(n_per_exp=60, exps=(1, 2, 3), seed=0):
    """Labelled rows are separable by current_mean; -1 rows get extreme values so they'd be obvious."""
    rng = np.random.default_rng(seed)
    parts = []
    for e in exps:
        labels = np.array([-1, 0, 1])[np.arange(n_per_exp) % 3]
        X = rng.normal(0, 1, (n_per_exp, len(FEATURE_COLUMNS))) + e * 10      # per-experiment offset
        X[:, 0] += np.where(labels == 1, 5, 0)
        X[labels == -1] = 1e6
        d = pd.DataFrame(X, columns=FEATURE_COLUMNS)
        d.insert(0, "welding_run_id", 1 + np.arange(n_per_exp) % 5)        # run IDs reused across exps
        d.insert(0, "exp_id", e)
        d.insert(0, "label", labels.astype(np.int8))
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


class Recorder(BaseEstimator, ClassifierMixin):
    """Records exactly what it is fitted on / asked to predict."""
    log: list = []

    def fit(self, X, y):
        Recorder.log.append({"fit_columns": list(X.columns), "fit_y": set(np.unique(y)),
                             "fit_n": len(X), "fit_max": float(np.max(np.asarray(X)))})
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        Recorder.log.append({"predict_columns": list(X.columns), "predict_n": len(X),
                             "predict_max": float(np.max(np.asarray(X)))})
        return np.ones(len(X), dtype=int)


def recorder_factory():
    return {"Recorder": Recorder()}


class TestSplits(unittest.TestCase):
    def setUp(self):
        self.df = make_df()

    def test_no_experiment_overlap(self):
        for f in loeo_folds(self.df):
            tr = set(self.df["exp_id"].iloc[f.train_idx])
            te = set(self.df["exp_id"].iloc[f.test_idx])
            self.assertEqual(te, {f.test_experiment})
            self.assertNotIn(f.test_experiment, tr)
            self.assertFalse(tr & te)
            self.assertEqual(np.intersect1d(f.train_idx, f.test_idx).size, 0)

    def test_each_experiment_evaluated_exactly_once(self):
        folds = loeo_folds(self.df)
        self.assertEqual(sorted(f.test_experiment for f in folds), [1, 2, 3])
        res = run_loeo(self.df, recorder_factory, verbose=False)
        counts = res["oof"]["row"].value_counts()
        labelled = np.flatnonzero(self.df["label"].isin([0, 1]))
        self.assertEqual(set(counts.index), set(labelled))     # every labelled row predicted ...
        self.assertTrue((counts == 1).all())                   # ... exactly once
        self.assertEqual(sorted(res["fold_metrics"]["test_experiment"]), [1, 2, 3])

    def test_unlabelled_excluded(self):
        for f in loeo_folds(self.df):
            self.assertFalse((self.df["label"].iloc[f.train_idx] == -1).any())
            self.assertFalse((self.df["label"].iloc[f.test_idx] == -1).any())
        Recorder.log = []
        res = run_loeo(self.df, recorder_factory, verbose=False)
        for entry in Recorder.log:
            if "fit_y" in entry:
                self.assertEqual(entry["fit_y"], {0, 1})
                self.assertLess(entry["fit_max"], 1e5)        # no -1 rows (value 1e6) seen in fit
            else:
                self.assertLess(entry["predict_max"], 1e5)    # nor in scoring
        self.assertFalse((res["oof"]["y_true"] == -1).any())
        n_lab = self.df["label"].isin([0, 1]).sum()
        self.assertEqual(res["fold_metrics"]["n_test"].sum(), n_lab)

    def test_metadata_not_features(self):
        X = feature_matrix(self.df)
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertEqual(len(X.columns), 14)
        Recorder.log = []
        run_loeo(self.df, recorder_factory, verbose=False)
        for entry in Recorder.log:
            cols = entry.get("fit_columns") or entry.get("predict_columns")
            self.assertEqual(cols, FEATURE_COLUMNS)
            for m in METADATA_COLS:
                self.assertNotIn(m, cols)

    def test_preprocessing_fitted_on_training_only(self):
        res = run_loeo(self.df, build_models, keep_models=True, verbose=False)
        X = feature_matrix(self.df)
        for f in res["folds"]:
            scaler = res["models"][("Logistic Regression", f.test_experiment)].named_steps["scaler"]
            np.testing.assert_allclose(scaler.mean_, X.iloc[f.train_idx].mean().to_numpy())
            self.assertEqual(scaler.n_samples_seen_, len(f.train_idx))
            # would differ if test rows (offset +10 per experiment) had been included
            self.assertFalse(np.allclose(scaler.mean_, X.iloc[np.r_[f.train_idx, f.test_idx]].mean().to_numpy()))

    def test_class_weight_balanced(self):
        for model in build_models().values():
            self.assertEqual(model.named_steps["clf"].class_weight, "balanced")

    def test_missing_class_fold_reported_not_hidden(self):
        df = make_df()
        df = df[~((df["exp_id"] == 2) & (df["label"] == 1))]        # exp 2 has no good rows
        folds = {f.test_experiment: f for f in loeo_folds(df)}
        self.assertFalse(folds[2].valid)
        res = run_loeo(df, recorder_factory, verbose=False)
        self.assertTrue(any("exp 2" in s for s in res["failures"]))
        self.assertEqual(sorted(res["fold_metrics"]["test_experiment"]), [1, 3])

    def test_distribution(self):
        d = experiment_distribution(self.df)
        self.assertEqual(d["rows"].sum(), len(self.df))
        self.assertTrue(d["has_both_classes"].all())
        self.assertEqual(int(d["unique_runs"].iloc[0]), 5)

    def test_validate_detects_leak(self):
        folds = loeo_folds(self.df)
        folds[0].train_idx = np.r_[folds[0].train_idx, folds[0].test_idx[:1]]
        with self.assertRaises(AssertionError):
            validate_folds(self.df, folds)


if __name__ == "__main__":
    unittest.main()
