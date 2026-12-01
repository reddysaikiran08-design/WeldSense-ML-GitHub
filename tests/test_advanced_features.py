"""Tests for advanced waveform features, their chunked extraction and the fair comparison.

Run: python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.advanced_evaluation import (FEATURE_SETS, combine, evaluate_feature_set,  # noqa: E402
                                     paired_within_run, summarise_within_run)
from src.advanced_features import (ADVANCED_FEATURE_COLUMNS, assert_finite, compute_advanced_features,  # noqa: E402
                                   cross_features, frequency_features, peak_count, time_domain_features)
from src.extract_advanced_features import OUTPUT_COLUMNS, extract  # noqa: E402
from src.extract_real_features import CURRENT_COLS, FEATURE_COLUMNS, VOLTAGE_COLS  # noqa: E402

FS = 100_000
N = 200
K = np.arange(N)


def cos_wave(freq_hz, amp=1.0, offset=0.0):
    return offset + amp * np.cos(2 * np.pi * freq_hz * K / FS)


# --------------------------------------------------------------------------- A. time domain
class TestTimeDomain(unittest.TestCase):
    def test_constant_signal(self):
        f = time_domain_features(np.full((1, N), 5.0))
        for k in ("mean_abs_diff1", "std_diff1", "mean_abs_diff2", "max_abs_diff1",
                  "zero_crossing_rate", "peak_count"):
            self.assertEqual(f[k][0], 0.0, k)
        self.assertAlmostEqual(f["crest_factor"][0], 1.0)
        self.assertEqual(time_domain_features(np.zeros((1, N)))["crest_factor"][0], 0.0)   # rms 0 fallback

    def test_step_change(self):
        x = np.r_[np.zeros(100), np.full(100, 10.0)][None]
        f = time_domain_features(x)
        self.assertAlmostEqual(f["mean_abs_diff1"][0], 10 / 199)
        self.assertAlmostEqual(f["std_diff1"][0], np.sqrt(100 / 199 - (10 / 199) ** 2))
        self.assertAlmostEqual(f["mean_abs_diff2"][0], 20 / 198)
        self.assertEqual(f["max_abs_diff1"][0], 10.0)
        self.assertAlmostEqual(f["zero_crossing_rate"][0], 1 / 199)
        self.assertEqual(f["peak_count"][0], 0)

    def test_crest_and_zero_crossings(self):
        self.assertAlmostEqual(time_domain_features([[0, 0, 0, 4.0]])["crest_factor"][0], 2.0)
        self.assertAlmostEqual(time_domain_features([[1, -1, 1, -1.0]])["zero_crossing_rate"][0], 1.0)

    def test_sinusoid(self):
        f = time_domain_features(cos_wave(10_000)[None])
        self.assertAlmostEqual(f["crest_factor"][0], np.sqrt(2), places=10)
        self.assertAlmostEqual(f["zero_crossing_rate"][0], 40 / 199)     # 20 cycles -> 40 crossings
        self.assertEqual(f["peak_count"][0], 19)                          # interior maxima (edges excluded)

    def test_peak_rule(self):
        self.assertEqual(peak_count([[0, 5, 0, 5, 0, 1, 0]])[0], 3)      # bump 1 >= 10% of range 5
        self.assertEqual(peak_count([[0, 5, 0, 5, 0, 0.2, 0]])[0], 2)    # bump 0.2 < 10% -> ignored


# --------------------------------------------------------------------------- B. frequency domain
class TestFrequencyDomain(unittest.TestCase):
    def test_pure_tones_and_bands(self):
        for freq, band in ((2_000, "low"), (5_000, "low"), (10_000, "mid"), (20_000, "mid"),
                           (30_000, "high"), (50_000, "high")):
            f = frequency_features(cos_wave(freq, amp=3, offset=100)[None])
            self.assertEqual(f["dominant_freq_hz"][0], freq)
            self.assertAlmostEqual(f["spectral_centroid_hz"][0], freq, places=6)
            self.assertAlmostEqual(f["spectral_entropy"][0], 0.0, places=10)
            self.assertAlmostEqual(f[f"power_ratio_{band}"][0], 1.0, places=10, msg=f"{freq} Hz")
            total = f["power_ratio_low"][0] + f["power_ratio_mid"][0] + f["power_ratio_high"][0]
            self.assertAlmostEqual(total, 1.0, places=10)

    def test_two_equal_tones(self):
        f = frequency_features((cos_wave(5_000) + cos_wave(30_000))[None])
        self.assertAlmostEqual(f["power_ratio_low"][0], 0.5)
        self.assertAlmostEqual(f["power_ratio_high"][0], 0.5)
        self.assertAlmostEqual(f["spectral_centroid_hz"][0], 17_500)
        self.assertAlmostEqual(f["spectral_entropy"][0], 1 / np.log2(100))   # 1 bit over 100 bins

    def test_constant_signal_fallback(self):
        f = frequency_features(np.full((1, N), 42.0))
        for k, v in f.items():
            self.assertEqual(v[0], 0.0, k)

    def test_bin_resolution_500hz(self):
        f = frequency_features(cos_wave(10_250)[None])            # between bins 10,000 and 10,500
        self.assertIn(f["dominant_freq_hz"][0], (10_000.0, 10_500.0))


# --------------------------------------------------------------------------- C. current-voltage
class TestCross(unittest.TestCase):
    def test_linear_relationships(self):
        i = cos_wave(10_000, amp=10, offset=100)[None]
        f = cross_features(i, 2 * i + 1)
        self.assertAlmostEqual(f["iv_corr"][0], 1.0)
        self.assertAlmostEqual(f["iv_cov"][0], 2 * 50.0)            # var(10 cos) = 50
        self.assertAlmostEqual(f["iv_diff_corr"][0], 1.0)
        self.assertAlmostEqual(cross_features(i, 300 - i)["iv_corr"][0], -1.0)

    def test_zero_variance(self):
        i = cos_wave(10_000, amp=10, offset=100)[None]
        f = cross_features(i, np.full((1, N), 24.0))
        self.assertEqual((f["iv_corr"][0], f["iv_diff_corr"][0]), (0.0, 0.0))
        self.assertAlmostEqual(f["iv_cov"][0], 0.0)

    def test_safe_ratio(self):
        f = cross_features([[10, 10, 0, 20.0]], [[20, 30, 5, 40.0]])
        r = np.array([2, 3, 2.0])
        self.assertAlmostEqual(f["vi_ratio_mean"][0], r.mean())
        self.assertAlmostEqual(f["vi_ratio_std"][0], r.std())
        self.assertAlmostEqual(f["vi_ratio_valid_fraction"][0], 0.75)

    def test_ratio_near_zero_and_negative_current(self):
        f = cross_features([[1.0, -1.3, 4.9, 0.0]], [[30, 60, 25, 55.0]])
        self.assertEqual((f["vi_ratio_mean"][0], f["vi_ratio_std"][0], f["vi_ratio_valid_fraction"][0]),
                         (0.0, 0.0, 0.0))


# --------------------------------------------------------------------------- all features / edge cases
class TestAllFeatures(unittest.TestCase):
    def test_columns_and_finiteness(self):
        rng = np.random.default_rng(0)
        cur = np.vstack([rng.uniform(30, 600, (50, N)), np.zeros((1, N)), np.full((1, N), 1e12),
                         np.full((1, N), -1.0), np.r_[np.zeros(100), np.full(100, 1e-9)][None]])
        vol = np.vstack([rng.uniform(10, 40, (50, N)), np.zeros((1, N)), np.full((1, N), 1e12),
                         np.full((1, N), 60.0), np.full((1, N), 24.0)])
        f = compute_advanced_features(cur, vol)
        self.assertEqual(list(f.columns), ADVANCED_FEATURE_COLUMNS)
        self.assertEqual(len(ADVANCED_FEATURE_COLUMNS), 32)
        self.assertEqual(len(f), 54)
        assert_finite(f)

    def test_assert_finite_raises(self):
        f = pd.DataFrame({"a": [1.0, np.nan], "b": [np.inf, 2.0]})
        with self.assertRaises(ValueError):
            assert_finite(f)

    def test_original_14_preserved(self):
        self.assertEqual(len(FEATURE_COLUMNS), 14)
        self.assertEqual(FEATURE_SETS["original_14"], FEATURE_COLUMNS)
        self.assertEqual(FEATURE_SETS["original_plus_advanced"][:14], FEATURE_COLUMNS)
        self.assertEqual(len(FEATURE_SETS["original_plus_advanced"]), 46)
        self.assertFalse(set(ADVANCED_FEATURE_COLUMNS) & set(FEATURE_COLUMNS))


# --------------------------------------------------------------------------- extraction script
def raw_rows(n, seed=0):
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame({"label": np.array([-1, 0, 1])[np.arange(n) % 3],
                         "exp_id": 1 + np.arange(n) // 4, "welding_run_id": 1 + np.arange(n) % 4})
    return pd.concat([meta, pd.DataFrame(rng.uniform(30, 600, (n, N)), columns=CURRENT_COLS),
                      pd.DataFrame(rng.uniform(10, 40, (n, N)), columns=VOLTAGE_COLS)], axis=1)


class TestExtraction(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def run_x(self, df, **kw):
        csv = self.tmp / "in.csv"
        df.to_csv(csv, index=False)
        out = self.tmp / "adv.parquet"
        s = extract(csv, out, self.tmp / "rep.txt", self.tmp / "rej.csv", chunksize=4, verbose=False, **kw)
        return s, pd.read_parquet(out)

    def test_output_and_metadata(self):
        df = raw_rows(11)
        s, out = self.run_x(df)
        self.assertEqual(list(out.columns), OUTPUT_COLUMNS)
        self.assertEqual(out.shape[1], 4 + 32)
        self.assertEqual(out["source_row"].tolist(), list(range(11)))
        for c in ("label", "exp_id", "welding_run_id"):
            np.testing.assert_array_equal(out[c].to_numpy(), df[c].to_numpy())
        self.assertIn(-1, set(out["label"]))
        self.assertEqual(s["labels"], {-1: 4, 0: 4, 1: 3})
        expected = compute_advanced_features(df[CURRENT_COLS].to_numpy(), df[VOLTAGE_COLS].to_numpy())
        np.testing.assert_allclose(out[ADVANCED_FEATURE_COLUMNS].to_numpy(), expected.to_numpy())

    def test_invalid_rows_reported(self):
        df = raw_rows(6)
        df.loc[2, "V_010"] = np.nan
        df.loc[4, "label"] = 7
        s, out = self.run_x(df)
        self.assertEqual((s["total"], s["valid"], s["rejected"]), (6, 4, 2))
        self.assertEqual(sorted(pd.read_csv(self.tmp / "rej.csv")["data_row"]), [2, 4])
        self.assertEqual(out["source_row"].tolist(), [0, 1, 3, 5])

    def test_no_overwrite(self):
        self.run_x(raw_rows(3))
        with self.assertRaises(FileExistsError):
            self.run_x(raw_rows(3))


# --------------------------------------------------------------------------- fair comparison
def eval_df(seed=0):
    """3 experiments x 3 runs: mixed (0 -1 1), all bad, unlabelled-only. Run IDs reused."""
    rng = np.random.default_rng(seed)
    runs = {1: [0] * 8 + [-1] * 3 + [1] * 8, 2: [0] * 8, 3: [-1] * 5}
    parts = []
    cols = FEATURE_SETS["original_plus_advanced"]
    for e in (1, 2, 3):
        for r, lab in runs.items():
            lab = np.array(lab)
            X = rng.normal(0, 1, (len(lab), len(cols)))
            X[:, 20] += np.where(lab == 1, 3, 0)              # an ADVANCED column carries signal
            d = pd.DataFrame(X, columns=cols)
            d.insert(0, "welding_run_id", r)
            d.insert(0, "exp_id", e)
            d.insert(0, "label", lab.astype(np.int8))
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


class TestComparison(unittest.TestCase):
    def test_same_folds_for_both_sets(self):
        df = eval_df()
        a = evaluate_feature_set(df, FEATURE_SETS["original_14"], verbose=False, label="o")
        b = evaluate_feature_set(df, FEATURE_SETS["original_plus_advanced"], verbose=False, label="a")
        cols = ["model", "test_experiment", "n_train", "n_test"]
        pd.testing.assert_frame_equal(a["fold_metrics"][cols], b["fold_metrics"][cols])
        self.assertEqual(sorted(a["fold_metrics"]["test_experiment"].unique()), [1, 2, 3])
        self.assertEqual(b["fold_metrics"]["n_features"].iloc[0], 46)
        # every window predicted once per model, only by its held-out fold
        w = b["window_predictions"]
        self.assertTrue((w["test_experiment"] == w["exp_id"]).all())
        self.assertEqual(w.groupby("model").size().tolist(), [len(df), len(df)])
        self.assertEqual(set(b["within_run"]["welding_run_id"]), {1})        # mixed runs only

    def test_metadata_and_nonfinite_rejected(self):
        df = eval_df()
        with self.assertRaises(ValueError):
            evaluate_feature_set(df, FEATURE_COLUMNS + ["exp_id"], verbose=False)
        df.loc[3, FEATURE_COLUMNS[0]] = np.nan
        with self.assertRaises(ValueError):
            evaluate_feature_set(df, FEATURE_COLUMNS, verbose=False)

    def test_combine_alignment(self):
        df = eval_df()
        orig = df[["label", "exp_id", "welding_run_id"] + FEATURE_COLUMNS]
        adv = df[["label", "exp_id", "welding_run_id"] + ADVANCED_FEATURE_COLUMNS].copy()
        adv.insert(0, "source_row", np.arange(len(adv)))
        self.assertEqual(combine(orig, adv).shape[1], 3 + 46)
        bad = adv.copy()
        bad.loc[0, "exp_id"] = 99
        with self.assertRaises(ValueError):
            combine(orig, bad)
        with self.assertRaises(ValueError):
            combine(orig.iloc[:-1], adv)

    def test_within_run_summaries(self):
        wrd = pd.DataFrame({"feature_set": ["o"] * 3 + ["a"] * 3, "model": ["M"] * 6,
                            "exp_id": [1, 1, 2] * 2, "welding_run_id": [1, 2, 1] * 2,
                            "difference_pts": [0.0, 2.0, -10.0, 20.0, 1.0, 30.0]})
        s = summarise_within_run(wrd).set_index(["feature_set", "scope"])
        r = s.loc[("a", "all experiments")]
        self.assertEqual(r.mixed_runs, 3)
        self.assertAlmostEqual(r.median_difference_pts, 20.0)
        self.assertAlmostEqual(r.pct_runs_bad_higher, 100.0)
        self.assertAlmostEqual(r.pct_runs_abs_difference_below_5, 100 / 3)
        self.assertEqual(s.loc[("o", "exp 2")].mixed_runs, 1)
        p = paired_within_run(wrd, base="o", new="a").iloc[0]
        self.assertEqual((p.runs_improved, p.runs_worse), (2, 1))
        self.assertAlmostEqual(p.median_change_pts, 20.0)


if __name__ == "__main__":
    unittest.main()
