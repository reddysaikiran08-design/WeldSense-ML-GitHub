"""Tests for run-level / segment-level analysis (small in-memory data, never the real file).

Run: python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.extract_real_features import FEATURE_COLUMNS  # noqa: E402
from src.run_level import (  # noqa: E402
    predict_all_heldout, run_level_metrics, run_summary, segment_ids, segment_summary,
)


def make_df(seed=0):
    """3 experiments. Run IDs are reused across experiments on purpose.
    Per experiment:  run 1 = mixed (0 -1 1), run 2 = all bad, run 3 = all good, run 4 = unlabelled only."""
    rng = np.random.default_rng(seed)
    runs = {1: [0] * 6 + [-1] * 3 + [1] * 6, 2: [0] * 8, 3: [1] * 8, 4: [-1] * 5}
    parts = []
    for e in (1, 2, 3):
        for r, labels in runs.items():
            labels = np.array(labels)
            X = rng.normal(0, 1, (len(labels), len(FEATURE_COLUMNS)))
            X[:, 0] += np.where(labels == 1, 4, 0)
            d = pd.DataFrame(X, columns=FEATURE_COLUMNS)
            d.insert(0, "welding_run_id", r)
            d.insert(0, "exp_id", e)
            d.insert(0, "label", labels.astype(np.int8))
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


def fake_win(rows):
    """rows: list of (exp, run, label, y_pred)."""
    w = pd.DataFrame(rows, columns=["exp_id", "welding_run_id", "label", "y_pred"])
    w["row"] = np.arange(len(w))
    w["model"] = "M"
    w["test_experiment"] = w["exp_id"]
    w["p_bad"] = (w["y_pred"] == 0).astype(float)
    w["segment"] = segment_ids(w)
    return w


class TestGrouping(unittest.TestCase):
    def test_runs_keyed_by_exp_and_run(self):
        # run id 7 exists in exp 1 and exp 2 -> must be two separate runs
        w = fake_win([(1, 7, 0, 0), (1, 7, 0, 0), (2, 7, 1, 1), (2, 7, 1, 0)])
        r = run_summary(w)
        self.assertEqual(len(r), 2)
        r1 = r[r.exp_id == 1].iloc[0]
        r2 = r[r.exp_id == 2].iloc[0]
        self.assertEqual((r1.actual_bad_windows, r1.actual_good_windows), (2, 0))
        self.assertEqual((r2.actual_bad_windows, r2.actual_good_windows), (0, 2))
        self.assertAlmostEqual(r2.predicted_bad_pct_all, 50.0)

    def test_segment_ids(self):
        w = fake_win([(1, 1, 0, 0), (1, 1, 0, 0), (1, 1, -1, 0), (1, 1, 0, 0), (1, 1, 1, 1),
                      (1, 2, 1, 1), (2, 1, 1, 1)])
        self.assertEqual(w["segment"].tolist(), [0, 0, 1, 2, 3, 0, 0])


class TestMixedAndUnlabelled(unittest.TestCase):
    def setUp(self):
        self.w = fake_win(
            [(1, 1, 0, 0)] * 3 + [(1, 1, -1, 0)] * 2 + [(1, 1, 1, 0)] * 1 + [(1, 1, 1, 1)] * 4   # mixed
            + [(1, 2, -1, 0)] * 3 + [(1, 2, -1, 1)] * 1                                       # unlabelled only
            + [(1, 3, 0, 0)] * 4                                                              # all bad
        )
        self.r = run_summary(self.w).set_index("welding_run_id")

    def test_mixed_run(self):
        m = self.r.loc[1]
        self.assertEqual(m.label_composition, "mixed")
        self.assertTrue(m.mixed_labels)
        self.assertEqual((m.total_windows, m.labelled_windows, m.unlabelled_windows), (10, 8, 2))
        self.assertEqual((m.actual_bad_windows, m.actual_good_windows), (3, 5))
        self.assertAlmostEqual(m.actual_bad_fraction_labelled, 3 / 8)
        self.assertAlmostEqual(m.predicted_bad_pct_labelled, 100 * 4 / 8)
        self.assertAlmostEqual(m.predicted_bad_pct_all, 100 * 6 / 10)
        self.assertAlmostEqual(m.predicted_bad_pct_unlabelled, 100.0)
        self.assertEqual(m.labelled_segments, 2)

    def test_no_majority_vote_label(self):
        for col in self.r.columns:
            self.assertNotIn("majority", col)
            self.assertNotIn(col, {"run_label", "run_ground_truth", "y_true"})

    def test_unlabelled_only_run(self):
        u = self.r.loc[2]
        self.assertEqual(u.label_composition, "unlabelled_only")
        self.assertEqual((u.labelled_windows, u.unlabelled_windows), (0, 4))
        self.assertTrue(np.isnan(u.actual_bad_fraction_labelled))
        self.assertTrue(np.isnan(u.predicted_bad_pct_labelled))
        self.assertTrue(np.isnan(u.abs_error_bad_fraction))
        self.assertAlmostEqual(u.predicted_bad_pct_all, 75.0)    # still described

    def test_metrics_exclude_unlabelled_and_mixed_from_pure_scoring(self):
        m = run_level_metrics(run_summary(self.w)).set_index("scope").loc["all experiments"]
        self.assertEqual(m.runs, 3)
        self.assertEqual(m.runs_with_labels, 2)          # unlabelled-only run excluded
        self.assertEqual(m.runs_unlabelled_only, 1)
        self.assertEqual(m.runs_mixed, 1)
        self.assertEqual(m.pure_runs_scored, 1)          # only the all-bad run
        self.assertAlmostEqual(m.bad_fraction_mae, np.mean([abs(0.5 - 3 / 8), 0.0]))

    def test_within_run_discrimination_mixed_only(self):
        from src.run_level import within_run_discrimination
        runs = run_summary(self.w)
        wrd = within_run_discrimination(segment_summary(self.w), runs)
        self.assertEqual(wrd["welding_run_id"].tolist(), [1])          # only the mixed run
        row = wrd.iloc[0]
        self.assertAlmostEqual(row.pred_bad_pct_on_bad_segments, 100.0)  # 3/3 bad windows predicted bad
        self.assertAlmostEqual(row.pred_bad_pct_on_good_segments, 20.0)  # 1/5 good windows predicted bad
        self.assertAlmostEqual(row.difference_pts, 80.0)

    def test_segments_single_label_only_labelled(self):
        s = segment_summary(self.w)
        self.assertEqual(len(s), 3)                      # run1: bad seg, good seg; run3: bad seg
        self.assertFalse((s["label"] == -1).any())
        good = s[(s.welding_run_id == 1) & (s.label == 1)].iloc[0]
        self.assertEqual(good.windows, 5)
        self.assertAlmostEqual(good.predicted_bad_pct, 20.0)
        self.assertEqual(good.segment_pred, 1)


class TestHeldOutPredictions(unittest.TestCase):
    def setUp(self):
        self.df = make_df()

    def test_every_window_predicted_once_by_its_heldout_fold(self):
        win = predict_all_heldout(self.df, verbose=False)
        for _, g in win.groupby("model"):
            self.assertEqual(sorted(g["row"]), list(range(len(self.df))))       # incl. unlabelled
            self.assertTrue((g["test_experiment"] == g["exp_id"]).all())

    def test_heldout_labels_not_used(self):
        """Changing/removing held-out labels must not change any prediction."""
        base = predict_all_heldout(self.df, verbose=False)
        # For the fold holding out exp 1, scramble exp 1 labels: since exp 1 is never in that
        # fold's training set, its predictions must be identical.
        df2 = self.df.copy()
        m = df2["exp_id"] == 1
        df2.loc[m, "label"] = np.where(df2.loc[m, "label"] == -1, -1, 1 - df2.loc[m, "label"])
        alt = predict_all_heldout(df2, verbose=False)
        a = base[base.exp_id == 1].sort_values(["model", "row"])
        b = alt[alt.exp_id == 1].sort_values(["model", "row"])
        np.testing.assert_array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())
        np.testing.assert_allclose(a["p_bad"].to_numpy(), b["p_bad"].to_numpy())

    def test_grouping_on_real_shaped_data(self):
        runs = run_summary(predict_all_heldout(self.df, verbose=False))
        one = runs[runs.model == "Logistic Regression"]
        self.assertEqual(len(one), 12)                                  # 3 exps x 4 runs, IDs reused
        self.assertEqual(one["total_windows"].sum(), len(self.df))
        comp = one.groupby("welding_run_id")["label_composition"].first().to_dict()
        self.assertEqual(comp, {1: "mixed", 2: "all_bad", 3: "all_good", 4: "unlabelled_only"})


if __name__ == "__main__":
    unittest.main()
