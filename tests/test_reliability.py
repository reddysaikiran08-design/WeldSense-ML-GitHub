"""Tests for the trust-aware reliability layer (src/reliability): metrics, calibration, novelty, policy.

Pure unit tests with hand-computed values and synthetic data; no models or saved results needed.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.reliability import calibration as rc  # noqa: E402
from src.reliability import metrics as rm  # noqa: E402
from src.reliability import novelty as rn  # noqa: E402
from src.reliability import policy as rp  # noqa: E402


class TestCalibrationMetrics(unittest.TestCase):
    def test_ece_hand_computed(self):
        # bin [0.9, 1]: acc 0.5 vs conf 0.9; bin [0.6, 0.7): acc 1 vs conf 0.6 -> 0.5*0.4 + 0.5*0.4
        self.assertAlmostEqual(rm.ece([0.9, 0.9, 0.6, 0.6], [1, 0, 1, 1], n_bins=10), 0.4)

    def test_perfectly_calibrated_bins_give_zero(self):
        conf = np.r_[np.full(10, 0.7), np.full(4, 0.25)]
        correct = np.r_[np.ones(7), np.zeros(3), np.ones(1), np.zeros(3)]
        self.assertAlmostEqual(rm.ece(conf, correct, 10), 0.0)

    def test_confidence_one_goes_to_last_bin(self):
        t = rm.reliability_table([1.0, 0.0], [1, 0], n_bins=5)
        self.assertEqual(int(t.n.iloc[-1]), 1)
        self.assertEqual(int(t.n.iloc[0]), 1)
        self.assertEqual(int(t.n.sum()), 2)

    def test_brier_and_nll(self):
        self.assertAlmostEqual(rm.brier([1.0, 0.0, 0.5], [1, 0, 1]), 0.25 / 3)
        self.assertAlmostEqual(rm.nll([0.5, 0.5], [1, 0]), np.log(2))
        self.assertTrue(np.isfinite(rm.nll([0.0, 1.0], [1, 0])))          # clipped, no inf

    def test_invalid_and_empty_inputs(self):
        with self.assertRaises(ValueError):
            rm.ece([0.5, np.nan], [1, 0])
        with self.assertRaises(ValueError):
            rm.ece([1.2], [1])
        with self.assertRaises(ValueError):
            rm.ece([0.5, 0.5], [1])
        self.assertTrue(np.isnan(rm.ece([], [])))
        self.assertTrue(np.isnan(rm.brier([], [])))


class TestSelectiveMetrics(unittest.TestCase):
    def test_aurc_hand_computed(self):
        # accepted in order 0.1, 0.2, 0.3, 0.4 -> risks 0, 1/2, 1/3, 1/2
        self.assertAlmostEqual(rm.aurc([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1]), (0 + 0.5 + 1 / 3 + 0.5) / 4)

    def test_ties_are_accepted_together(self):
        rc_df = rm.risk_coverage([0.1, 0.1, 0.3, 0.3], [0, 1, 0, 1])
        self.assertEqual(rc_df.accepted.tolist(), [2, 4])
        self.assertAlmostEqual(rm.aurc([0.1, 0.1, 0.3, 0.3], [0, 1, 0, 1]), 0.5)
        # tie result does not depend on the input order
        self.assertAlmostEqual(rm.aurc([0.1, 0.1, 0.3, 0.3], [1, 0, 1, 0]), 0.5)

    def test_pooled_ratio_risk_with_opportunities(self):
        rc_df = rm.risk_coverage([1, 2], [1, 3], [4, 4])
        self.assertEqual(rc_df.risk.tolist(), [0.25, 0.5])
        self.assertAlmostEqual(rm.total_risk([1, 3], [4, 4]), 0.5)
        with self.assertRaises(ValueError):
            rm.risk_coverage([1], [2], [1])                     # more errors than opportunities

    def test_oracle_and_random_bounds(self):
        rng = np.random.default_rng(0)
        e = (rng.random(500) < 0.3).astype(float)
        s = rng.random(500)
        self.assertLessEqual(rm.oracle_aurc(e), rm.aurc(s, e) + 1e-12)
        self.assertLessEqual(rm.oracle_aurc(e), rm.aurc(e, e) + 1e-12)
        self.assertAlmostEqual(rm.aurc(np.zeros(500), e), rm.total_risk(e))    # one tie group = full coverage

    def test_risk_at_coverage_boundary(self):
        s, e = [0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1]
        r = rm.risk_at_coverage(s, e, None, 0.5)
        self.assertEqual((r["coverage"], r["risk"]), (0.5, 0.0))
        self.assertEqual(rm.risk_at_coverage(s, e, None, 0.49)["coverage"], 0.25)
        self.assertEqual(rm.risk_at_coverage(s, e, None, 0.1)["coverage"], 0.0)

    def test_selective_summary(self):
        out = rm.selective_summary([True, True, False, False], [0, 1, 1, 1])
        self.assertEqual((out["coverage"], out["risk_accepted"], out["risk_flagged"], out["risk_all"]), (0.5, 0.5, 1.0, 0.75))
        self.assertTrue(np.isnan(rm.selective_summary([False, False], [0, 1])["risk_accepted"]))

    def test_empty_curve(self):
        self.assertTrue(rm.risk_coverage([], []).empty)
        self.assertTrue(np.isnan(rm.aurc([], [])))

    def test_auroc_and_balanced_accuracy(self):
        self.assertEqual(rm.auroc([3, 4], [1, 2]), 1.0)
        self.assertEqual(rm.auroc([1, 2], [1, 2]), 0.5)
        self.assertAlmostEqual(rm.balanced_accuracy([0, 0, 1, 1], [0, 1, 1, 1]), 0.75)


class TestCalibrators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        z = rng.normal(0, 3, 20000)
        cls.y = (rng.random(z.size) < rc.sigmoid(z / 3)).astype(float)      # truth: temperature 3
        cls.p = rc.sigmoid(z)

    def test_temperature_recovers_planted_value(self):
        c = rc.Calibrator("temperature").fit(self.p, self.y)
        self.assertAlmostEqual(c.params["T"], 3.0, delta=0.2)
        self.assertLess(rm.ece(c.predict(self.p), self.y), rm.ece(self.p, self.y) / 5)

    def test_platt_and_isotonic_reduce_nll_and_keep_order(self):
        for m in ("platt", "isotonic"):
            q = rc.Calibrator(m).fit(self.p, self.y).predict(self.p)
            self.assertLess(rm.nll(q, self.y), rm.nll(self.p, self.y))
            order = np.argsort(self.p)
            self.assertTrue(np.all(np.diff(q[order]) >= -1e-12), m)

    def test_per_class_fallback_and_roundtrip(self):
        cls = np.r_[np.zeros(self.p.size - 10, int), np.ones(10, int)]       # class 1 too small -> global map
        c = rc.Calibrator("platt_per_class").fit(self.p, self.y, cls)
        self.assertIn("0", c.params["per_class"])
        self.assertNotIn("1", c.params["per_class"])
        c2 = rc.Calibrator.from_dict(c.to_dict())
        np.testing.assert_allclose(c.predict(self.p, cls), c2.predict(self.p, cls))
        with self.assertRaises(ValueError):
            c.predict(self.p)                                                # class ids required

    def test_identity_and_errors(self):
        np.testing.assert_array_equal(rc.Calibrator("identity").predict([0.2, 0.7]), [0.2, 0.7])
        with self.assertRaises(ValueError):
            rc.Calibrator("magic")
        with self.assertRaises(RuntimeError):
            rc.Calibrator("platt").predict([0.5])
        with self.assertRaises(ValueError):
            rc.Calibrator("platt").fit([0.5, 0.5], [1, 2])
        with self.assertRaises(ValueError):
            rc.Calibrator("platt").fit([], [])
        self.assertEqual(rc.Calibrator("platt").fit([0.2, 0.8], [0, 1]).predict([]).size, 0)

    def test_selection_is_reproducible_and_grouped(self):
        g = np.arange(self.p.size) % 7
        a = rc.select_calibrator(self.p, self.y, g, methods=("identity", "temperature", "platt"))
        b = rc.select_calibrator(self.p, self.y, g, methods=("identity", "temperature", "platt"))
        self.assertEqual(a, b)
        self.assertNotEqual(a[0], "identity")
        with self.assertRaises(ValueError):
            rc.select_calibrator(self.p, self.y, np.zeros(self.p.size))     # one group cannot be cross-validated


class TestNovelty(unittest.TestCase):
    def test_mahalanobis_flags_shift_and_threshold_quantile(self):
        rng = np.random.default_rng(2)
        m = rn.MahalanobisNovelty(0.99).fit(rng.normal(size=(3000, 8)))
        held = m.score(rng.normal(size=(2000, 8)))
        tau = m.set_threshold(held)
        self.assertAlmostEqual(tau, np.quantile(held, 0.99))
        self.assertAlmostEqual(np.mean(held >= tau), 0.01, delta=0.002)
        self.assertGreater(m.flag(rng.normal(4, 1, size=(200, 8))).mean(), 0.95)

    def test_scale_invariance_and_roundtrip(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(500, 5))
        a = rn.MahalanobisNovelty().fit(X)
        b = rn.MahalanobisNovelty().fit(X * [1, 10, 100, 1000, 1e4])
        q = rng.normal(size=(20, 5))
        np.testing.assert_allclose(a.score(q), b.score(q * [1, 10, 100, 1000, 1e4]), rtol=1e-6)
        a.set_threshold(a.score(q))
        c = rn.MahalanobisNovelty.from_dict(a.to_dict())
        np.testing.assert_allclose(a.score(q), c.score(q))
        self.assertEqual(a.threshold_, c.threshold_)

    def test_constant_feature_and_errors(self):
        X = np.c_[np.random.default_rng(4).normal(size=(50, 3)), np.ones(50)]
        m = rn.MahalanobisNovelty().fit(X)
        self.assertTrue(np.all(np.isfinite(m.score(X))))
        with self.assertRaises(ValueError):
            m.score(np.ones((2, 3)))                    # wrong dimension
        with self.assertRaises(ValueError):
            rn.MahalanobisNovelty().fit(np.ones((2, 3)))
        with self.assertRaises(RuntimeError):
            rn.MahalanobisNovelty().score(X)
        with self.assertRaises(RuntimeError):
            m.flag(X)                                   # threshold not set
        with self.assertRaises(ValueError):
            m.score(np.full((1, 4), np.nan))

    def test_knn_exclude_self(self):
        X = np.random.default_rng(5).normal(size=(100, 6))
        k = rn.KNNNovelty(3).fit(X)
        self.assertTrue(np.allclose(k.score(X[:5]) > 0, True))
        self.assertTrue(np.all(k.score(X[:5], exclude_self=True) >= k.score(X[:5]) - 1e-12))


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.pol = rp.Policy(tau_u=0.2, tau_d=10.0, tau_r=50.0)

    def test_ips_formula(self):
        np.testing.assert_allclose(rp.ips([0.1, 0.4], [5.0, 0.0], self.pol), [100 * (0.6 * 0.5 + 0.4 * 0.5), 60.0])

    def test_state_boundaries_and_precedence(self):
        s = rp.states([0.2, 0.1999, 0.3, 0.0, 0.0], [0.0, 0.0, 10.0, 9.999, 0.0], self.pol)
        self.assertEqual(s[0], rp.UNCERTAIN)            # U == 1 exactly
        self.assertEqual(s[1], rp.REVIEW)               # IPS 59.97 >= 50
        self.assertEqual(s[2], rp.UNFAMILIAR)           # unfamiliar takes precedence over uncertain
        self.assertEqual(s[3], rp.AUTOMATED)            # IPS 39.996 < 50
        self.assertEqual(s[4], rp.AUTOMATED)
        d = rp.decide(0.0, 10.0, self.pol)
        self.assertEqual(d["state"], rp.UNFAMILIAR)
        self.assertIn("Unfamiliar input — prediction reliability may be reduced.", d["explanation"])

    def test_review_threshold_meets_target_on_fitting_data(self):
        rng = np.random.default_rng(6)
        u, d = rng.random(4000) * 0.3, rng.random(4000) * 12
        for target in (0.3, 0.5, 0.7):
            pol = rp.Policy(tau_u=0.25, tau_d=11.0, target_coverage=target)
            pol.tau_r = rp.fit_review_threshold(u, d, pol)
            share = np.mean(rp.states(u, d, pol) == rp.AUTOMATED)
            self.assertLessEqual(share, target + 1e-12)
            self.assertGreater(share, target - 0.01)

    def test_target_above_eligible_share(self):
        pol = rp.Policy(tau_u=0.1, tau_d=1.0, target_coverage=1.0)
        pol.tau_r = rp.fit_review_threshold([0.0, 0.0, 0.5], [0.0, 0.0, 0.0], pol)
        self.assertEqual(list(rp.states([0.0, 0.0, 0.5], [0.0, 0.0, 0.0], pol)), [rp.AUTOMATED, rp.AUTOMATED, rp.UNCERTAIN])

    def test_invalid_policy_and_inputs(self):
        with self.assertRaises(ValueError):
            rp.Policy(tau_u=0, tau_d=1)
        with self.assertRaises(ValueError):
            rp.Policy(tau_u=1, tau_d=1, w_u=0.7, w_d=0.7)
        with self.assertRaises(ValueError):
            rp.ips([-0.1], [0.0], self.pol)
        with self.assertRaises(ValueError):
            rp.states([np.nan], [0.0], self.pol)
        self.assertEqual(rp.Policy.from_dict(self.pol.to_dict()), self.pol)
        self.assertEqual(rp.states([], [], self.pol).size, 0)


if __name__ == "__main__":
    unittest.main()
