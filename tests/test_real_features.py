"""Tests for real-data feature extraction (uses small temporary CSVs, never the real file).

Run: python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.extract_real_features import (  # noqa: E402
    CURRENT_COLS, EXPECTED_COLUMNS, FEATURE_COLUMNS, METADATA_COLS, OUTPUT_COLUMNS, VOLTAGE_COLS,
    SchemaError, compute_signal_features, extract, validate_header,
)


def make_rows(n, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array([-1, 0, 1])[np.arange(n) % 3]
    df = pd.DataFrame({
        "label": labels,
        "exp_id": 1 + np.arange(n) // 4,
        "welding_run_id": 1 + np.arange(n) % 4,          # run IDs reused across experiments
    })
    cur = pd.DataFrame(rng.uniform(30, 600, (n, 200)), columns=CURRENT_COLS)
    vol = pd.DataFrame(rng.uniform(10, 40, (n, 200)), columns=VOLTAGE_COLS)
    return pd.concat([df, cur, vol], axis=1)


class TmpDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_extract(self, df, chunksize=4):
        csv = self.tmp / "in.csv"
        df.to_csv(csv, index=False)
        out = self.tmp / "out" / "f.parquet"
        s = extract(csv, out, self.tmp / "report.txt", self.tmp / "out" / "rej.csv",
                    chunksize=chunksize, verbose=False)
        return s, pd.read_parquet(out), out


class TestFeatureCalculations(unittest.TestCase):
    def test_known_values(self):
        f = compute_signal_features(np.array([[1.0, -1.0, 1.0, -1.0]]))
        self.assertAlmostEqual(f["mean"][0], 0.0)
        self.assertAlmostEqual(f["std"][0], 1.0)
        self.assertAlmostEqual(f["rms"][0], 1.0)
        self.assertEqual(f["min"][0], -1.0)
        self.assertEqual(f["max"][0], 1.0)
        self.assertEqual(f["peak_to_peak"][0], 2.0)
        self.assertEqual(f["median"][0], 0.0)

    def test_known_values_second(self):
        f = compute_signal_features(np.array([[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]]))
        self.assertAlmostEqual(f["mean"][0], 5.0)
        self.assertAlmostEqual(f["std"][0], 2.0)                       # population std
        self.assertAlmostEqual(f["rms"][0], np.sqrt(232 / 8))
        self.assertEqual((f["min"][0], f["max"][0], f["peak_to_peak"][0]), (2.0, 9.0, 7.0))
        self.assertAlmostEqual(f["median"][0], 4.5)

    def test_row_wise_and_constant(self):
        f = compute_signal_features(np.array([[3.0, 3.0, 3.0], [0.0, 3.0, 6.0]]))
        np.testing.assert_allclose(f["mean"], [3.0, 3.0])
        np.testing.assert_allclose(f["std"], [0.0, np.sqrt(6.0)])
        np.testing.assert_allclose(f["median"], [3.0, 3.0])
        np.testing.assert_allclose(f["peak_to_peak"], [0.0, 6.0])


class TestHeaderValidation(unittest.TestCase):
    def test_expected_header_passes(self):
        self.assertEqual(len(EXPECTED_COLUMNS), 403)
        validate_header(EXPECTED_COLUMNS)

    def test_wrong_order_fails(self):
        cols = EXPECTED_COLUMNS.copy()
        cols[3], cols[4] = cols[4], cols[3]          # swap I_000 and I_001
        with self.assertRaises(SchemaError):
            validate_header(cols)

    def test_missing_column_fails(self):
        with self.assertRaises(SchemaError):
            validate_header(EXPECTED_COLUMNS[:-1])

    def test_extract_refuses_bad_csv(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "bad.csv"
            make_rows(3).drop(columns=["V_199"]).to_csv(csv, index=False)
            out = Path(d) / "o.parquet"
            with self.assertRaises(SchemaError):
                extract(csv, out, Path(d) / "r.txt", Path(d) / "x.csv", verbose=False)
            self.assertFalse(out.exists())


class TestOutputTable(TmpDirCase):
    def test_17_columns(self):
        s, out, _ = self.run_extract(make_rows(10))
        self.assertEqual(list(out.columns), OUTPUT_COLUMNS)
        self.assertEqual(len(FEATURE_COLUMNS), 14)
        self.assertEqual(len(METADATA_COLS), 3)
        self.assertEqual(out.shape[1], 17)
        self.assertEqual(len([c for c in out.columns if c not in METADATA_COLS]), 14)

    def test_metadata_and_labels_preserved(self):
        df = make_rows(11)
        s, out, _ = self.run_extract(df, chunksize=4)   # spans several chunks
        self.assertEqual(len(out), 11)
        np.testing.assert_array_equal(out["label"].to_numpy(), df["label"].to_numpy())
        np.testing.assert_array_equal(out["exp_id"].to_numpy(), df["exp_id"].to_numpy())
        np.testing.assert_array_equal(out["welding_run_id"].to_numpy(), df["welding_run_id"].to_numpy())
        self.assertIn(-1, set(out["label"]))            # -1 not converted to good/bad
        self.assertEqual(s["label_counts"], {-1: 4, 0: 4, 1: 3})
        self.assertEqual(s["n_exp_runs"], len(set(zip(df["exp_id"], df["welding_run_id"]))))
        self.assertEqual(s["n_experiments"], df["exp_id"].nunique())

    def test_feature_values_match_raw_signals(self):
        df = make_rows(5)
        _, out, _ = self.run_extract(df)
        cur = df[CURRENT_COLS].to_numpy()
        vol = df[VOLTAGE_COLS].to_numpy()
        np.testing.assert_allclose(out["current_mean"], cur.mean(1))
        np.testing.assert_allclose(out["current_median"], np.median(cur, 1))
        np.testing.assert_allclose(out["voltage_rms"], np.sqrt((vol**2).mean(1)))
        np.testing.assert_allclose(out["voltage_peak_to_peak"], vol.max(1) - vol.min(1))

    def test_invalid_rows_reported_not_silent(self):
        df = make_rows(9).astype({"I_010": object})
        df.loc[1, "I_005"] = np.nan              # missing sample
        df.loc[4, "V_100"] = np.inf              # non-finite sample
        df.loc[6, "label"] = 5                   # invalid label
        df.loc[7, "I_010"] = "abc"               # non-numeric
        s, out, _ = self.run_extract(df)
        self.assertEqual(s["total_rows"], 9)
        self.assertEqual(s["valid_rows"], 5)
        self.assertEqual(s["rejected_rows"], 4)
        self.assertEqual(len(out), 5)
        rej = pd.read_csv(self.tmp / "out" / "rej.csv")
        self.assertEqual(sorted(rej["data_row"]), [1, 4, 6, 7])
        self.assertTrue(rej["reasons"].str.len().gt(0).all())
        self.assertTrue(np.isfinite(out[FEATURE_COLUMNS].to_numpy()).all())
        report = (self.tmp / "report.txt").read_text(encoding="utf-8")
        self.assertIn("Rows rejected/dropped:  4", report)

    def test_no_overwrite_without_flag(self):
        self.run_extract(make_rows(3))
        with self.assertRaises(FileExistsError):
            self.run_extract(make_rows(3))

    def test_parquet_written_in_row_groups(self):
        _, _, path = self.run_extract(make_rows(10), chunksize=4)
        self.assertEqual(pq.ParquetFile(path).metadata.num_row_groups, 3)   # one per chunk


if __name__ == "__main__":
    unittest.main()
