"""Tests for the training stability monitor's predeclared stop rules (no training, no GPU needed)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from src.image_detection.stability import SAT_STOP, stop_reasons
    HAVE = True
except ImportError:          # torch / ultralytics not installed
    HAVE = False

TRAIN = {"box_loss": 2.0, "cls_loss": 1.5, "dfl_loss": 1.5}
VAL = {"val/box_loss": 2.0, "val/cls_loss": 1.6, "val/dfl_loss": 1.5, "metrics/mAP50(B)": 0.5}


@unittest.skipUnless(HAVE, "image-branch dependencies not installed")
class TestStopRules(unittest.TestCase):
    def test_healthy_epoch_passes(self):
        self.assertEqual(stop_reasons(TRAIN, VAL, 0.0004, 16, 16, {}), [])

    def test_smoke_failure_is_caught(self):
        val = {**VAL, "val/cls_loss": 1918.78, "val/dfl_loss": 56.2}
        r = stop_reasons({**TRAIN, "cls_loss": 3.8}, val, 0.50, 16, 16, {})
        self.assertTrue(any("saturation" in x for x in r))
        self.assertTrue(any("val cls loss" in x for x in r))

    def test_saturation_threshold(self):
        self.assertEqual(stop_reasons(TRAIN, VAL, SAT_STOP, 16, 16, {}), [])
        self.assertTrue(stop_reasons(TRAIN, VAL, SAT_STOP + 0.001, 16, 16, {}))

    def test_non_finite_loss(self):
        self.assertIn("non-finite loss", stop_reasons({**TRAIN, "box_loss": float("nan")}, VAL, 0.0, 16, 16, {}))

    def test_batch_change(self):
        self.assertTrue(any("batch size" in x for x in stop_reasons(TRAIN, VAL, 0.0, 8, 16, {})))

    def test_validation_spike_relative_to_best_so_far(self):
        best = {}
        self.assertEqual(stop_reasons(TRAIN, VAL, 0.0, 16, 16, best), [])
        self.assertEqual(stop_reasons(TRAIN, {**VAL, "val/box_loss": 3.9}, 0.0, 16, 16, best), [])   # < 2x 2.0
        r = stop_reasons(TRAIN, {**VAL, "val/box_loss": 4.1}, 0.0, 16, 16, best)
        self.assertTrue(any("spike" in x and "val/box_loss" in x for x in r))
        self.assertEqual(best["val/box_loss"], 2.0)


@unittest.skipUnless(HAVE, "image-branch dependencies not installed")
class TestUltralyticsInternals(unittest.TestCase):
    def test_oom_retry_counter_used_by_trainer(self):
        """The OOM guard relies on BaseTrainer._oom_retries; fail loudly if Ultralytics changes it."""
        import inspect

        from ultralytics.engine.trainer import BaseTrainer
        src = inspect.getsource(BaseTrainer)
        self.assertIn("self._oom_retries >= 3", src)
        self.assertIn('self.run_callbacks("on_train_epoch_start")', src)


if __name__ == "__main__":
    unittest.main()
