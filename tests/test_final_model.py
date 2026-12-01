"""Tests for the final demo model (src.final_model).

Small in-memory data for the logic; real-data checks run only when the saved files exist.
Run: python -m unittest discover -s tests -v
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src import final_model as fm  # noqa: E402
from src.advanced_features import compute_advanced_features  # noqa: E402
from src.evaluation import score  # noqa: E402
from src.extract_real_features import compute_feature_table  # noqa: E402

HAVE_MODEL = fm.MODEL_PATH.exists() and fm.HELDOUT_PATH.exists()
HAVE_FEATURES = config.REAL_FEATURES_PATH.exists()
HAVE_RAW = config.REAL_CSV_PATH.exists()


def signals(seed=0, n=1):
    rng = np.random.default_rng(seed)
    t = np.arange(200)
    cur = 150 + 20 * np.sin(2 * np.pi * t / 25) + rng.normal(0, 3, (n, 200))
    vol = 22 + 2 * np.cos(2 * np.pi * t / 40) + rng.normal(0, 0.5, (n, 200))
    return cur, vol


def tiny_df(seed=0, n=300):
    """Feature table with labels -1/0/1 in 2 experiments; feature 0 separates bad/good."""
    rng = np.random.default_rng(seed)
    lab = rng.choice([-1, 0, 1], n)
    X = rng.normal(0, 1, (n, len(fm.FEATURES)))
    X[:, 0] += np.where(lab == 0, -2, 2)
    df = pd.DataFrame(X, columns=fm.FEATURES)
    df.insert(0, "welding_run_id", rng.integers(1, 4, n))
    df.insert(0, "exp_id", rng.integers(1, 3, n))
    df.insert(0, "label", lab.astype(np.int8))
    return df


class TestFeatureConsistency(unittest.TestCase):
    def test_same_functions_as_extraction(self):
        cur, vol = signals()
        got = fm.features_for_window(cur[0], vol[0])
        ref = pd.concat([compute_feature_table(cur, vol), compute_advanced_features(cur, vol)], axis=1)[fm.FEATURES]
        self.assertEqual(list(got.columns), fm.FEATURES)
        self.assertEqual(got.shape, (1, 46))
        np.testing.assert_array_equal(got.to_numpy(), ref.to_numpy())

    def test_feature_list_is_the_evaluated_46(self):
        from src.advanced_evaluation import FEATURE_SETS, NON_FEATURES
        self.assertEqual(fm.FEATURES, FEATURE_SETS["original_plus_advanced"])
        self.assertFalse(set(fm.FEATURES) & NON_FEATURES)

    def test_wrong_shape_rejected(self):
        cur, vol = signals()
        with self.assertRaises(ValueError):
            fm.features_for_window(cur[0, :199], vol[0, :199])

    def test_consistency_check_detects_mismatch(self):
        cur, vol = signals()
        f = fm.features_for_window(cur[0], vol[0])
        self.assertTrue(fm.feature_consistency(f, f.iloc[0])["match"])
        altered = f.iloc[0].copy()
        altered["voltage_rms"] *= 1.01
        c = fm.feature_consistency(f, altered)
        self.assertFalse(c["match"])
        self.assertEqual(c["mismatched"], ["voltage_rms"])


class TestTrainingAndArtifact(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_trains_on_labelled_windows_only(self):
        df = tiny_df()
        model, info = fm.train_final(df)
        n_lab = int(df.label.isin([0, 1]).sum())
        self.assertEqual(model.named_steps["scaler"].n_samples_seen_, n_lab)
        self.assertEqual(info["labelled_windows"], n_lab)
        self.assertEqual(info["unlabelled_windows_excluded"], int((df.label == -1).sum()))
        # changing the features of unlabelled windows must not change the fitted model
        df2 = df.copy()
        df2.loc[df2.label == -1, fm.FEATURES] = 1e6
        model2, _ = fm.train_final(df2)
        np.testing.assert_array_equal(model.named_steps["clf"].coef_, model2.named_steps["clf"].coef_)

    def test_save_load_roundtrip_and_prediction_output(self):
        df = tiny_df()
        model, info = fm.train_final(df)
        p = self.tmp / "m.joblib"
        fm.save_artifact(fm.make_artifact(model, info), p)
        art = fm.load_artifact(p)
        out = fm.predict(art, df[fm.FEATURES])
        self.assertEqual(list(out.columns), ["predicted_label", "predicted_name", "p_bad", "p_good"])
        np.testing.assert_allclose(out.p_bad + out.p_good, 1.0)
        self.assertTrue(out.p_bad.between(0, 1).all())
        self.assertTrue(out.predicted_label.isin([0, 1]).all())
        np.testing.assert_array_equal(out.predicted_label, np.where(out.p_bad > 0.5, 0, 1))
        self.assertTrue((out.predicted_name == out.predicted_label.map({0: "Bad", 1: "Good"})).all())
        np.testing.assert_allclose(out.p_bad, model.predict_proba(df[fm.FEATURES])[:, 0])
        # column order of the input does not matter (model selects its own feature columns)
        shuffled = df[fm.FEATURES[::-1]]
        np.testing.assert_allclose(fm.predict(art, shuffled).p_bad, out.p_bad)

    def test_invalid_artifacts_rejected(self):
        model, info = fm.train_final(tiny_df())
        art = fm.make_artifact(model, info)
        with self.assertRaises(fm.ModelArtifactError):
            fm.validate_artifact({**art, "feature_columns": fm.FEATURES[:-1]})
        with self.assertRaises(fm.ModelArtifactError):
            fm.validate_artifact({k: v for k, v in art.items() if k != "pipeline"})
        with self.assertRaises(fm.ModelArtifactError):
            fm.load_artifact(self.tmp / "missing.joblib")


class TestUnlabelledHandling(unittest.TestCase):
    def test_verification_status(self):
        self.assertEqual(fm.verification_status(-1, 0), "unverifiable")
        self.assertEqual(fm.verification_status(-1, 1), "unverifiable")
        self.assertEqual(fm.verification_status(0, 0), "agrees")
        self.assertEqual(fm.verification_status(1, 0), "disagrees")
        with self.assertRaises(ValueError):
            fm.verification_status(2, 0)

    def test_unlabelled_window_still_gets_a_prediction(self):
        df = tiny_df()
        art = fm.make_artifact(*fm.train_final(df))
        unl = df[df.label == -1].head(5)
        out = fm.predict(art, unl)
        self.assertEqual(len(out), 5)
        for lab, pl in zip(unl.label, out.predicted_label):
            self.assertEqual(fm.verification_status(lab, pl), "unverifiable")


@unittest.skipUnless(HAVE_MODEL and HAVE_FEATURES, "saved final model / processed features not available")
class TestSavedRealModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.advanced_evaluation import load_combined
        cls.df = load_combined()
        cls.art = fm.load_artifact()
        cls.held = pd.read_parquet(fm.HELDOUT_PATH)

    def test_artifact_loads_and_matches_dataset(self):
        tr = self.art["training"]
        y = self.df.label
        self.assertEqual(tr["labelled_windows"], int(y.isin([0, 1]).sum()))
        self.assertEqual((tr["bad_windows"], tr["good_windows"]), (int((y == 0).sum()), int((y == 1).sum())))
        self.assertEqual(tr["experiments"], [1, 2, 3, 4])
        self.assertEqual(self.art["feature_columns"], fm.FEATURES)

    def test_heldout_predictions_reproduce_saved_loeo_metrics(self):
        """The saved LOEO metrics are unchanged and come from held-out models, not from the demo model."""
        saved = pd.read_csv(fm.SAVED_FOLD_METRICS)
        saved = saved[(saved.feature_set == fm.FEATURE_SET) & (saved.model == fm.MODEL_NAME)].set_index("test_experiment")
        h = self.held
        np.testing.assert_array_equal(h.row.to_numpy(), np.arange(len(self.df)))
        self.assertTrue((h.exp_id == h.test_experiment).all())
        for e, g in h[h.label != -1].groupby("exp_id"):
            m = score(g.label.to_numpy(), g.y_pred.to_numpy())
            self.assertAlmostEqual(m["balanced_accuracy"], saved.loc[e, "balanced_accuracy"], places=12)
        demo = fm.predict(self.art, self.df[fm.FEATURES]).p_bad.to_numpy()
        self.assertGreater(np.abs(demo - h.p_bad.to_numpy()).max(), 1e-3,
                           "held-out predictions must not be the demo model's predictions")

    @unittest.skipUnless(HAVE_RAW, "raw CSV not available")
    def test_raw_window_features_match_processed(self):
        from src.dashboard import raw_windows as rw
        off = rw.load_row_index()
        for r in (0, 5000, 181017, 250001, len(self.df) - 1):
            m = self.df.iloc[r]
            w = rw.read_window(r, off, m[["label", "exp_id", "welding_run_id"]].to_dict())
            c = fm.feature_consistency(fm.features_for_window(w.current, w.voltage), m)
            self.assertTrue(c["match"], (r, c))


if __name__ == "__main__":
    unittest.main()
