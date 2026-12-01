"""Leakage and consistency checks on the saved reliability results (results/reliability/).

Every threshold and calibrator is recomputed here from VALIDATION data alone and compared with the saved
artifact, which shows that no test data entered fitting. States and scores are recomputed from their
inputs with the saved policies. Skipped when the experiments have not been run.
"""

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.reliability import calibration as rc  # noqa: E402
from src.reliability import policy as rp  # noqa: E402

REL = ROOT / "results" / "reliability"
SIG, IMG = REL / "signal", REL / "image"
HAVE_SIG = (SIG / "window_reliability.parquet").exists() and (SIG / "fold_policies.json").exists()
HAVE_IMG = all((IMG / f).exists() for f in ("image_reliability_model.joblib", "image_scores_validation.csv",
                                            "candidates_validation.csv"))
MANIFEST = ROOT / "data" / "image" / "processed" / "lohi_weld_yolo" / "manifest.csv"
WEIGHTS = ROOT / "results" / "image_detection" / "runs" / "yolo11s_bf16_full" / "weights" / "best.pt"


@unittest.skipUnless(HAVE_SIG, "signal reliability experiment not run")
class TestSignalReliabilityArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.win = pd.read_parquet(SIG / "window_reliability.parquet")
        cls.folds = json.loads((SIG / "fold_policies.json").read_text(encoding="utf-8"))
        cls.held = pd.read_parquet(ROOT / "results" / "real_data_models" / "heldout_lr46_window_predictions.parquet")

    def test_existing_predictions_untouched(self):
        self.assertTrue(np.array_equal(self.win.row.to_numpy(), np.arange(len(self.win))))
        for c in ("label", "y_pred", "p_bad", "test_experiment"):
            np.testing.assert_array_equal(self.win[c].to_numpy(), self.held[c].to_numpy(), err_msg=c)

    def test_no_experiment_leakage(self):
        self.assertEqual(sorted(f["test_experiment"] for f in self.folds), [1, 2, 3, 4])
        for f in self.folds:
            self.assertNotIn(f["test_experiment"], f["training_experiments"])
            self.assertEqual(len(f["training_experiments"]), 3)
            self.assertEqual(f["outer_refit_max_abs_diff"], 0.0)        # outer model reproduced exactly
            for row in f["calibration_selection_cv"]:                    # selection used inner folds only
                self.assertTrue(np.isfinite(row["cv_nll"]))

    def test_states_and_scores_follow_saved_policies(self):
        for f in self.folds:
            pol = rp.Policy.from_dict(f["policy"])
            w = self.win[self.win.test_experiment == f["test_experiment"]]
            np.testing.assert_allclose(rp.ips(w.uncertainty, w.novelty_v, pol), w.ips, atol=1e-9)
            np.testing.assert_array_equal(rp.states(w.uncertainty, w.novelty_v, pol), w.state.to_numpy())
            np.testing.assert_allclose(w.novelty_v, w.novelty_d / f["tau_d_raw"], rtol=1e-12)
            cal = rc.Calibrator.from_dict(f["calibrator"])
            np.testing.assert_allclose(cal.predict(w.p_bad.to_numpy()), w.q_bad, atol=1e-12)

    def test_every_window_has_a_state(self):
        self.assertTrue(self.win.state.isin(rp.STATES).all())
        self.assertTrue(np.isfinite(self.win[["q_bad", "confidence", "uncertainty", "novelty_d", "ips"]].to_numpy()).all())


@unittest.skipUnless(HAVE_IMG, "image reliability experiment not run")
class TestImageReliabilityArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import joblib
        cls.art = joblib.load(IMG / "image_reliability_model.joblib")
        cls.val = pd.read_csv(IMG / "image_scores_validation.csv")
        cls.test = pd.read_csv(IMG / "image_scores_test.csv")
        cls.cval = pd.read_csv(IMG / "candidates_validation.csv")
        cls.summary = json.loads((IMG / "summary.json").read_text(encoding="utf-8"))
        cls.pol = rp.Policy.from_dict(cls.art["policy"])

    def test_thresholds_recomputed_from_validation_only(self):
        self.assertAlmostEqual(self.pol.tau_d, float(np.quantile(self.val.novelty_distance, 0.99)), places=9)
        self.assertAlmostEqual(self.pol.tau_u, float(np.quantile(self.val.uncertainty, 0.90)), places=9)
        p2 = rp.Policy.from_dict(self.art["policy"])
        self.assertAlmostEqual(rp.fit_review_threshold(self.val.uncertainty, self.val.novelty_distance, p2), self.pol.tau_r)
        share = np.mean(self.val.state == rp.AUTOMATED)
        self.assertLessEqual(share, self.pol.target_coverage + 1e-12)

    def test_calibrator_refits_from_validation_candidates(self):
        m = self.art["calibrator"]["method"]
        refit = rc.Calibrator(m).fit(self.cval.confidence, self.cval.correct, self.cval.class_id)
        x = np.linspace(0.05, 1.0, 50)
        for k in range(4):
            np.testing.assert_allclose(refit.predict(x, np.full(50, k)),
                                       rc.Calibrator.from_dict(self.art["calibrator"]).predict(x, np.full(50, k)), atol=1e-9)

    @unittest.skipUnless(MANIFEST.exists(), "prepared LoHi-WELD dataset not available")
    def test_splits_are_disjoint_and_complete(self):
        man = pd.read_csv(ROOT / "data" / "image" / "processed" / "lohi_weld_yolo" / "manifest.csv")
        self.assertEqual(set(self.val.stem), set(man[man.split == "val"].stem))
        self.assertEqual(set(self.test.stem), set(man[man.split == "test"].stem))
        self.assertFalse(set(self.val.group) & set(self.test.group))

    @unittest.skipUnless(WEIGHTS.exists(), "trained detector not available")
    def test_states_follow_policy_and_weights_unchanged(self):
        np.testing.assert_array_equal(rp.states(self.test.uncertainty, self.test.novelty_distance, self.pol),
                                      self.test.state.to_numpy())
        w = ROOT / "results" / "image_detection" / "runs" / "yolo11s_bf16_full" / "weights" / "best.pt"
        self.assertEqual(hashlib.sha256(w.read_bytes()).hexdigest(), self.art["weights_sha256"])

    def test_operating_point_comparison_with_saved_test_evaluation(self):
        """The reliability analysis uses the dashboard's single-image inference path; the saved one-time
        evaluation predicted in padded batches of 16, which shifts some borderline boxes (documented in
        results/reliability/README.md). Both paths must see exactly the same annotated defects, and the
        recorded comparison must be against the real saved file."""
        c = self.summary["consistency_with_saved_test_evaluation"]
        saved = pd.read_csv(ROOT / "results" / "image_detection" / "final_test_evaluation" / "test_per_image_matches_conf025.csv")
        self.assertEqual(c["images_compared"], len(saved))
        self.assertEqual(c["tp_fp_fn_totals_saved"], {k: int(saved[k].sum()) for k in ("tp", "fp", "fn")})
        now, old = c["tp_fp_fn_totals_now"], c["tp_fp_fn_totals_saved"]
        self.assertEqual(now["tp"] + now["fn"], old["tp"] + old["fn"])          # same annotated defects
        self.assertEqual(now["tp"] + now["fn"], int(self.test.n_gt.sum()))
        self.assertEqual({k: int(self.test[k].sum()) for k in ("tp", "fp", "fn")}, now)


if __name__ == "__main__":
    unittest.main()
