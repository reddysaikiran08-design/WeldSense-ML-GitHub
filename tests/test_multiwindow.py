"""Tests for multi-window block construction, labelling and aggregation (small synthetic CSVs only).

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

from src.advanced_features import compute_advanced_features  # noqa: E402
from src.extract_real_features import CURRENT_COLS, VOLTAGE_COLS, compute_feature_table  # noqa: E402
from src.multiwindow import (BLOCK_FEATURES, aggregate_rows_to_blocks, block_status, extract)  # noqa: E402


def raw(runs, seed=0):
    """runs: list of (exp_id, run_id, [labels...]) in CSV order."""
    rng = np.random.default_rng(seed)
    parts = []
    for e, r, labels in runs:
        n = len(labels)
        m = pd.DataFrame({"label": labels, "exp_id": e, "welding_run_id": r})
        parts.append(pd.concat([m, pd.DataFrame(rng.uniform(30, 600, (n, 200)), columns=CURRENT_COLS),
                                pd.DataFrame(rng.uniform(10, 40, (n, 200)), columns=VOLTAGE_COLS)], axis=1))
    return pd.concat(parts, ignore_index=True)


class Base(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def run_x(self, df, w=4, chunksize=5):
        csv = self.tmp / "in.csv"
        df.to_csv(csv, index=False)
        out = self.tmp / f"mw_{chunksize}.parquet"
        s = extract(csv, out, self.tmp / f"rep_{chunksize}.txt", w=w, chunksize=chunksize,
                    overwrite=True, verbose=False)
        return s, pd.read_parquet(out)


class TestBoundaries(Base):
    def test_never_cross_run_or_experiment(self):
        # run id 1 reused in exp 1 and exp 2; lengths 10, 6, 9 with w=4
        df = raw([(1, 1, [0] * 10), (1, 2, [1] * 6), (2, 1, [-1] * 9)])
        s, b = self.run_x(df)
        self.assertEqual(len(b), 2 + 1 + 2)
        for _, blk in b.iterrows():
            rows = df.iloc[blk.first_source_row: blk.first_source_row + 4]
            self.assertEqual(rows["exp_id"].nunique(), 1)
            self.assertEqual(rows["welding_run_id"].nunique(), 1)
            self.assertEqual((rows["exp_id"].iloc[0], rows["welding_run_id"].iloc[0]),
                             (blk.exp_id, blk.welding_run_id))
        self.assertEqual(b["first_source_row"].tolist(), [0, 4, 10, 16, 20])
        self.assertEqual(sum(s["dropped"].values()), 2 + 2 + 1)        # trailing rows counted
        self.assertEqual(s["dropped"], {0: 2, 1: 2, -1: 1})

    def test_chunk_boundaries_do_not_matter(self):
        df = raw([(1, 1, [0] * 13), (1, 2, [1] * 11), (3, 1, [0, 0, 1, 1, -1, -1, -1, -1, 0, 0, 0, 0])])
        _, a = self.run_x(df, chunksize=3)
        _, b = self.run_x(df, chunksize=1000)
        pd.testing.assert_frame_equal(a, b)

    def test_non_contiguous_run_raises(self):
        df = raw([(1, 1, [0] * 4), (1, 2, [1] * 4), (1, 1, [0] * 4)])
        with self.assertRaises(ValueError):
            self.run_x(df)

    def test_invalid_row_breaks_block(self):
        df = raw([(1, 1, [0] * 10)])
        df.loc[5, "I_003"] = np.nan
        s, b = self.run_x(df)
        self.assertEqual(len(s["invalid"]), 1)
        self.assertEqual(b["first_source_row"].tolist(), [0, 6])      # row 4 dropped, row 5 invalid
        self.assertEqual(s["dropped"], {0: 1})


class TestLabels(Base):
    def test_status_strategy(self):
        st, lab = block_status(np.array([4, 0, 0, 2, 3, 0]), np.array([0, 4, 0, 2, 0, 1]),
                               np.array([0, 0, 4, 0, 1, 3]), 4)
        self.assertEqual(st.tolist(), ["bad", "good", "unlabelled", "mixed", "mixed", "mixed"])
        self.assertEqual(lab.tolist(), [0, 1, -1, -1, -1, -1])

    def test_extracted_labels_and_unlabelled_preserved(self):
        df = raw([(1, 1, [0] * 4 + [0, 0, 1, 1] + [-1] * 4 + [0, 0, 0, -1] + [1] * 4)])
        _, b = self.run_x(df)
        self.assertEqual(b["label_status"].tolist(), ["bad", "mixed", "unlabelled", "mixed", "good"])
        self.assertEqual(b["label"].tolist(), [0, -1, -1, -1, 1])
        self.assertEqual(b[["n_bad", "n_good", "n_unlabelled"]].values.tolist(),
                         [[4, 0, 0], [2, 2, 0], [0, 0, 4], [3, 0, 1], [0, 4, 0]])

    def test_features_on_concatenated_signal(self):
        df = raw([(1, 1, [0] * 8)])
        _, b = self.run_x(df)
        cur = df[CURRENT_COLS].to_numpy()[:4].reshape(1, -1)
        vol = df[VOLTAGE_COLS].to_numpy()[:4].reshape(1, -1)
        exp = pd.concat([compute_feature_table(cur, vol), compute_advanced_features(cur, vol)], axis=1)
        np.testing.assert_allclose(b[BLOCK_FEATURES].iloc[0].to_numpy(), exp[BLOCK_FEATURES].iloc[0].to_numpy())
        self.assertEqual(len(BLOCK_FEATURES), 46)


class TestAggregation(unittest.TestCase):
    def test_mean_p_bad_rule(self):
        blocks = pd.DataFrame({"first_source_row": [0, 2]})
        win = pd.DataFrame({"model": "M", "row": [0, 1, 2, 3], "p_bad": [0.9, 0.2, 0.4, 0.5]})
        yp, pb = aggregate_rows_to_blocks(blocks, win, w=2)["M"]
        np.testing.assert_allclose(pb, [0.55, 0.45])
        self.assertEqual(yp.tolist(), [0, 1])                # bad (0) if mean P(bad) >= 0.5


if __name__ == "__main__":
    unittest.main()
