"""Checks of the distributed result summaries against the values quoted in README.md."""

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dashboard import reliability_data as rd  # noqa: E402

R = ROOT / "results"


class TestQuotedResults(unittest.TestCase):
    def test_signal_balanced_accuracy(self):
        a = pd.read_csv(R / "real_data_advanced_features" / "aggregate_metrics.csv").set_index(["feature_set", "model"])
        for key, v in {("original_14", "Logistic Regression"): 0.701, ("original_14", "Random Forest"): 0.587,
                       ("original_plus_advanced", "Logistic Regression"): 0.715,
                       ("original_plus_advanced", "Random Forest"): 0.619}.items():
            self.assertEqual(round(float(a.loc[key, "pooled_balanced_accuracy"]), 3), v)

    def test_self_training_changes_are_negligible(self):
        d = pd.read_csv(R / "real_data_semi_supervised" / "supervised_vs_self_training.csv").pooled_balanced_accuracy_delta
        self.assertEqual([round(float(x), 3) for x in d], [0.001, 0.005, 0.004, -0.001])

    def test_image_test_metrics(self):
        t = json.loads((R / "image_detection/final_test_evaluation/test_metrics.json").read_text(encoding="utf-8"))["test"]
        self.assertEqual([round(t[k], 3) for k in ("precision", "recall", "mAP50", "mAP50_95")], [0.638, 0.597, 0.644, 0.265])

    def test_image_reliability(self):
        p = rd.csv("image", "policy_results.csv")
        p = p[(p.split == "test") & (p.scope == "all")].iloc[0]
        self.assertEqual([round(100 * v, 1) for v in (p.coverage, p.risk_all, p.risk_accepted)], [66.4, 51.8, 46.2])

    def test_random_baseline_is_the_expected_value(self):
        raw = rd.csv("image", "selective_metrics.csv")
        s = rd.with_expected_random(raw)
        s = s[s.split == "test"].set_index("score")
        self.assertEqual(round(float(s.loc["random order", "aurc"]), 3), 0.518)
        self.assertEqual(round(float(s.loc["inspection priority score", "aurc"]), 3), 0.462)
        self.assertEqual(round(float(raw[(raw.split == "test") & (raw.score == "random order")].aurc.iloc[0]), 3), 0.539)

    def test_signal_policy_fails_on_experiment_3(self):
        p = rd.csv("signal", "policy_results.csv").set_index("scope").loc["experiment 3"]
        self.assertEqual([round(100 * v, 1) for v in (p.risk_all, p.risk_accepted)], [25.2, 34.2])


if __name__ == "__main__":
    unittest.main()
