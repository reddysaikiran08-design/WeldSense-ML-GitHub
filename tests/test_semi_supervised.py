"""Tests for the self-training evaluation (small in-memory data, never the real file).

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

from src.evaluation import loeo_folds  # noqa: E402
from src.semi_supervised import FEATURES, fit_fold, run, sample_labelled, training_indices  # noqa: E402

MARK = 1e6          # feature value placed on held-out rows so any leak into fitting is detectable


def make_df(seed=0, n_lab=60, n_unl=40):
    """3 experiments, each: one mixed run (0 / -1 / 1 segments) + extra unlabelled windows."""
    rng = np.random.default_rng(seed)
    parts = []
    for e in (1, 2, 3):
        lab = np.r_[np.zeros(n_lab // 2), np.full(n_unl, -1), np.ones(n_lab // 2)].astype(np.int8)
        X = rng.normal(0, 1, (len(lab), len(FEATURES)))
        X[:, 0] += np.where(lab == 1, 3, np.where(lab == 0, -3, rng.choice([-3, 3], len(lab))))
        d = pd.DataFrame(X, columns=FEATURES)
        d.insert(0, "welding_run_id", 1)
        d.insert(0, "exp_id", e)
        d.insert(0, "label", lab)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


class Recorder(BaseEstimator, ClassifierMixin):
    """Confident dummy classifier that logs every X it sees during fitting/pseudo-labelling."""
    seen: list = []

    def fit(self, X, y):
        Recorder.seen.append(("fit", float(np.max(np.abs(np.asarray(X)))), set(np.unique(y))))
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        Recorder.seen.append(("proba", float(np.max(np.abs(np.asarray(X)))), None))
        p_good = (np.asarray(X)[:, 0] > 0).astype(float) * 0.98 + 0.01
        return np.c_[1 - p_good, p_good]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


class TestSampling(unittest.TestCase):
    def test_fraction_stratified_and_deterministic(self):
        y = np.r_[np.zeros(600), np.ones(400)].astype(int)
        idx = np.arange(1000)
        for frac in (0.10, 0.25, 0.50):
            s = sample_labelled(idx, y, frac, seed=42)
            self.assertEqual(len(s), int(round(frac * 1000)))
            self.assertAlmostEqual((y[s] == 0).mean(), 0.6, delta=0.005)     # class ratio preserved
            self.assertEqual(len(set(s)), len(s))
            np.testing.assert_array_equal(s, sample_labelled(idx, y, frac, seed=42))
            self.assertFalse(np.array_equal(s, sample_labelled(idx, y, frac, seed=7)))
        np.testing.assert_array_equal(sample_labelled(idx, y, 1.0), idx)

    def test_training_indices_exclude_heldout(self):
        df = make_df()
        y, exp = df["label"].to_numpy(), df["exp_id"].to_numpy()
        for f in loeo_folds(df):
            for frac in (0.1, 0.25, 0.5, 1.0):
                lab, unl = training_indices(df, f, frac)
                self.assertFalse((exp[lab] == f.test_experiment).any())
                self.assertFalse((exp[unl] == f.test_experiment).any())      # no held-out unlabelled
                self.assertTrue(np.isin(lab, f.train_idx).all())
                self.assertTrue((y[unl] == -1).all())
                self.assertEqual(len(unl), ((y == -1) & (exp != f.test_experiment)).sum())


class TestLeakage(unittest.TestCase):
    def test_heldout_rows_never_seen_during_fit(self):
        df = make_df()
        X = df[FEATURES].copy()
        for f in loeo_folds(df):
            Xm = X.copy()
            Xm.loc[df["exp_id"] == f.test_experiment, FEATURES[1]] = MARK
            Recorder.seen = []
            r = fit_fold(df, Xm, f, 0.5, "self_training", base_factory=Recorder)
            self.assertTrue(Recorder.seen)
            for kind, mx, ys in Recorder.seen:
                self.assertLess(mx, MARK, f"held-out data reached {kind}")
                if kind == "fit":
                    self.assertTrue(ys <= {0, 1})
            self.assertGreater(r["pseudo"]["pseudo_labels"], 0)
            # pseudo-labels only on training-experiment unlabelled windows
            self.assertTrue(np.isin(r["pseudo"]["pseudo_idx"], r["unlabelled_idx"]).all())
            self.assertFalse((df["exp_id"].to_numpy()[r["pseudo"]["pseudo_idx"]] == f.test_experiment).any())

    def test_test_labels_not_used(self):
        """Flipping held-out labels changes neither predictions nor pseudo-labels."""
        df = make_df()
        a = run(df, fractions=(0.5,), verbose=False)
        df2 = df.copy()
        m = (df2["exp_id"] == 2) & (df2["label"] != -1)
        df2.loc[m, "label"] = 1 - df2.loc[m, "label"]
        b = run(df2, fractions=(0.5,), verbose=False)
        wa = a["window_predictions"].query("exp_id == 2").sort_values(["model", "row"])
        wb = b["window_predictions"].query("exp_id == 2").sort_values(["model", "row"])
        np.testing.assert_array_equal(wa["y_pred"].to_numpy(), wb["y_pred"].to_numpy())
        np.testing.assert_allclose(wa["p_bad"].to_numpy(), wb["p_bad"].to_numpy())
        pa = a["pseudo"].query("test_experiment == 2")
        pb = b["pseudo"].query("test_experiment == 2")
        np.testing.assert_array_equal(pa[["pseudo_labels", "pseudo_bad", "pseudo_good"]].to_numpy(),
                                      pb[["pseudo_labels", "pseudo_bad", "pseudo_good"]].to_numpy())

    def test_metadata_not_features(self):
        for c in ("label", "exp_id", "welding_run_id", "source_row"):
            self.assertNotIn(c, FEATURES)
        self.assertEqual(len(FEATURES), 46)


class TestRun(unittest.TestCase):
    def test_reproducible_and_complete(self):
        df = make_df()
        a = run(df, fractions=(0.25, 1.0), verbose=False)
        b = run(df, fractions=(0.25, 1.0), verbose=False)
        pd.testing.assert_frame_equal(a["fold_metrics"].drop(columns="fit_seconds"),
                                      b["fold_metrics"].drop(columns="fit_seconds"))
        pd.testing.assert_frame_equal(a["pseudo"], b["pseudo"])
        fm = a["fold_metrics"]
        self.assertEqual(len(fm), 2 * 3 * 2)                         # fractions x folds x methods
        self.assertEqual(sorted(fm["test_experiment"].unique()), [1, 2, 3])
        # same labelled subset size for both methods at each fraction/fold
        g = fm.groupby(["labelled_fraction", "test_experiment"])["n_labelled_train"].nunique()
        self.assertTrue((g == 1).all())
        self.assertTrue((fm.loc[fm.method == "supervised", "n_pseudo_labels"] == 0).all())
        # each experiment's windows predicted once per arm
        w = a["window_predictions"]
        self.assertTrue((w.groupby("model").size() == len(df)).all())
        self.assertTrue((w["test_experiment"] == w["exp_id"]).all())


if __name__ == "__main__":
    unittest.main()
