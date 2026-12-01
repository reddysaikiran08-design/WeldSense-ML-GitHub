"""Tests for WeldSense-ML (synthetic prototype). Run: python -m unittest discover -s tests -v"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.features import extract_features, feature_columns, signal_features  # noqa: E402
from src.models import artifacts_exist, predict, train_and_evaluate  # noqa: E402
from src.synthetic_data import DEFECT_TYPES, generate_dataset, generate_weld  # noqa: E402


class TestSyntheticData(unittest.TestCase):
    def test_dataset_shapes_and_labels(self):
        ds = generate_dataset(n_welds=50, seed=1)
        self.assertEqual(ds["current"].shape, ds["voltage"].shape)
        self.assertEqual(ds["current"].shape[0], 50)
        self.assertTrue(set(np.unique(ds["label"])) <= {0, 1})
        self.assertTrue(bool(ds["is_synthetic"]))

    def test_reproducible(self):
        a, b = generate_dataset(n_welds=10, seed=3), generate_dataset(n_welds=10, seed=3)
        np.testing.assert_array_equal(a["current"], b["current"])

    def test_all_defects(self):
        rng = np.random.default_rng(0)
        for d in DEFECT_TYPES:
            w = generate_weld(rng, "Bad", defect=d, severity=0.8)
            self.assertEqual(w["defect"], d)
            self.assertTrue(np.all(w["current"] >= 0))


class TestFeatures(unittest.TestCase):
    def test_known_values(self):
        x = np.array([1.0, -1.0, 1.0, -1.0])
        mean, std, rms, mn, mx, ptp, energy = signal_features(x, sample_rate=2)
        self.assertAlmostEqual(mean, 0.0)
        self.assertAlmostEqual(std, 1.0)
        self.assertAlmostEqual(rms, 1.0)
        self.assertEqual((mn, mx, ptp), (-1.0, 1.0, 2.0))
        self.assertAlmostEqual(energy, 2.0)  # sum(x^2)=4, dt=0.5

    def test_table(self):
        cur, vol = np.ones((3, 100)), np.full((3, 100), 2.0)
        df = extract_features(cur, vol)
        self.assertEqual(list(df.columns), feature_columns())
        self.assertEqual(len(df.columns), 14)
        self.assertEqual(len(df), 3)


class TestModels(unittest.TestCase):
    def test_train_and_predict(self):
        ds = generate_dataset(n_welds=200, seed=5)
        X = extract_features(ds["current"], ds["voltage"])
        models, report = train_and_evaluate(X, ds["label"])
        self.assertEqual(report["data_source"], "SYNTHETIC")
        for m in report["models"].values():
            for k in ("accuracy", "precision", "recall", "f1"):
                self.assertTrue(0.0 <= m[k] <= 1.0)
            self.assertEqual(np.array(m["confusion_matrix"]).sum(), report["n_test"])
        preds = predict(models, X.iloc[[0]])
        self.assertEqual(len(preds), 2)
        self.assertTrue(set(preds["prediction"]) <= {"Good", "Bad"})


class TestDashboard(unittest.TestCase):
    """Runs the archived synthetic-prototype mode of app.py headlessly (requires: python -m src.train)."""

    @unittest.skipUnless(artifacts_exist() and config.SYNTHETIC_DATASET_PATH.exists(),
                         "synthetic prototype not generated (run: python -m src.train --regenerate)")
    def test_app_runs(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
        self.assertFalse(at.exception, at.exception)
        at.sidebar.radio(key="mode").set_value("Synthetic prototype (archived)").run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.tabs), 3)
        self.assertTrue(any("SYNTHETIC PROTOTYPE" in e.value for e in at.error))

        # Switch the prediction input to a freshly generated Bad weld
        at.radio(key="syn_source").set_value("Generate a new synthetic weld").run()
        self.assertFalse(at.exception, at.exception)
        quality = next(s for s in at.selectbox if s.label == "Quality to simulate")
        quality.set_value("Bad").run()
        self.assertFalse(at.exception, at.exception)
        model_metrics = [m.label for m in at.metric]
        self.assertIn("Logistic Regression", model_metrics)
        self.assertIn("Random Forest", model_metrics)


if __name__ == "__main__":
    unittest.main()
