"""Tests for the image-detector inference interface and its dashboard tab.

Model-dependent tests use VALIDATION images (the test split was evaluated once and is not reused here).
Skipped when the trained weights or torch/ultralytics are unavailable.
"""

import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from src.image_detection import inference as inf
    from src.image_detection.config import CLASS_NAMES, PROCESSED_ROOT
    import ultralytics  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False
HAVE_MODEL = HAVE_DEPS and inf.DEFAULT_WEIGHTS.exists() and (PROCESSED_ROOT / "images" / "val").is_dir()


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@unittest.skipUnless(HAVE_DEPS, "image-branch dependencies not installed")
class TestInputHandling(unittest.TestCase):
    def test_invalid_bytes_rejected(self):
        with self.assertRaises(inf.InvalidImage):
            inf.read_image(b"definitely not an image")

    def test_grayscale_png_converted_to_rgb(self):
        im = inf.read_image(png_bytes(np.full((40, 120), 128, np.uint8)))
        self.assertEqual((im.mode, im.size), ("RGB", (120, 40)))

    def test_missing_weights_reported(self):
        with self.assertRaises(inf.DetectorUnavailable):
            inf.load_detector(Path(tempfile.gettempdir()) / "no_such_weights.pt")

    def test_counts_filter_and_draw_on_synthetic_detections(self):
        import pandas as pd
        d = pd.DataFrame({"class_id": [0, 3, 3], "class_name": ["pore", "stain", "stain"],
                          "confidence": [0.9, 0.3, 0.1], "x1": [1, 5, 9], "y1": [1, 2, 3], "x2": [4, 8, 12], "y2": [4, 6, 7]})
        self.assertEqual(inf.class_counts(inf.filter_conf(d, 0.25)), {"pore": 1, "deposit": 0, "discontinuity": 0, "stain": 1})
        self.assertEqual(list(inf.class_counts(d)), CLASS_NAMES)
        img = Image.new("RGB", (100, 30))
        out = inf.draw(img, d)
        self.assertEqual(out.width % 100, 0)                     # small images enlarged by an integer factor
        self.assertGreaterEqual(out.width, 900)

    def test_render_display_copy_is_sharp_and_undistorted(self):
        """Display copies never exceed st.image's 1460-px resample limit, keep the aspect ratio, enlarge small
        images by an integer nearest-neighbour factor (original pixels preserved) and are lossless PNG."""
        import io as _io
        import pandas as pd
        d = pd.DataFrame({"class_id": [0], "class_name": ["pore"], "confidence": [0.9],
                          "x1": [10.0], "y1": [5.0], "x2": [30.0], "y2": [20.0]})
        rng = np.random.default_rng(0)
        small = Image.fromarray(rng.integers(0, 255, (40, 200, 3), dtype=np.uint8))     # low-res LoHi-WELD size
        out = inf.render(small, d.iloc[0:0])
        self.assertEqual(out.size, (1400, 280))                                         # factor 7, no distortion
        np.testing.assert_array_equal(np.asarray(out)[::7, ::7], np.asarray(small))     # pixels unchanged
        for w, h in [(780, 195), (4000, 1000), (1460, 365)]:
            o = inf.render(Image.new("RGB", (w, h), (90, 90, 90)), d)
            self.assertLessEqual(o.width, inf.DISPLAY_WIDTH)
            self.assertAlmostEqual(o.width / o.height, w / h, delta=0.02)
        full = inf.render(Image.new("RGB", (4000, 1000)), d, width=4000)                # full-resolution copy
        self.assertEqual(full.size, (4000, 1000))
        self.assertEqual(Image.open(_io.BytesIO(inf.to_png(out))).format, "PNG")

    def test_ground_truth_parsing(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            p = tmp / "a.txt"
            p.write_text("2 0.5 0.5 0.2 0.4\n0 0.1 0.1 0.1 0.1\n", encoding="utf-8")
            g = inf.ground_truth(p, 200, 50)
            self.assertEqual(g.class_name.tolist(), ["discontinuity", "pore"])
            self.assertAlmostEqual(g.x1[0], 80.0)
            self.assertAlmostEqual(g.y2[0], 35.0)
            self.assertTrue(inf.ground_truth(tmp / "missing.txt", 10, 10).empty)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(HAVE_MODEL, "trained detector not available")
class TestDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = inf.load_detector()
        val = sorted((PROCESSED_ROOT / "images" / "val").glob("*.jpg"))
        cls.images = [val[i] for i in np.linspace(0, len(val) - 1, 8).astype(int)]      # high- and low-res

    def test_output_schema_and_ranges(self):
        im = inf.read_image(self.images[0])
        d = inf.detect(self.model, im)
        self.assertEqual(list(d.columns), inf.COLUMNS)
        self.assertTrue(d.class_name.isin(CLASS_NAMES).all())
        self.assertTrue(((d.confidence >= inf.BASE_CONF) & (d.confidence <= 1)).all())
        self.assertTrue(((d.x1 >= -1) & (d.x2 <= im.width + 1) & (d.y1 >= -1) & (d.y2 <= im.height + 1)).all())
        self.assertTrue(d.confidence.is_monotonic_decreasing)

    def test_slider_filter_equals_running_at_threshold(self):
        """Filtering the low-confidence run == running the detector at that confidence."""
        for path in self.images:
            im = inf.read_image(path)
            base = inf.detect(self.model, im)
            arr = np.asarray(im)[..., ::-1].copy()
            for conf in (0.25, 0.5):
                direct = self.model.predict(arr, imgsz=inf.IMGSZ, conf=conf, verbose=False)[0].boxes
                f = inf.filter_conf(base, conf)
                self.assertEqual(len(f), len(direct), f"{path.name} conf {conf}")
                if len(f):
                    a = np.sort(f[["x1", "y1", "x2", "y2"]].to_numpy(), axis=0)
                    b = np.sort(direct.xyxy.cpu().numpy(), axis=0)
                    np.testing.assert_allclose(a, b, atol=0.5)

    def test_bytes_and_path_inputs_agree(self):
        p = self.images[-1]
        a = inf.detect(self.model, inf.read_image(p))
        b = inf.detect(self.model, inf.read_image(p.read_bytes()))
        np.testing.assert_allclose(a[["confidence", "x1", "y1", "x2", "y2"]].to_numpy(),
                                   b[["confidence", "x1", "y1", "x2", "y2"]].to_numpy(), atol=1e-4)


@unittest.skipUnless(HAVE_MODEL, "trained detector not available")
class TestDashboardImageTab(unittest.TestCase):
    def _app(self):
        """App with the (lazy) Image Defect Detection tab selected, as a click on the tab would."""
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        st.cache_data.clear()
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
        at.session_state["nav"] = "Image Defect Detection"
        return at

    def test_card_colours_match_box_colours(self):
        from src.dashboard import theme as th
        self.assertEqual(th.CLASS_HEX, {k: "#%02x%02x%02x" % v for k, v in inf.CLASS_COLORS.items()})

    def test_per_class_table_matches_test_metrics(self):
        import json
        at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        tm = json.loads(inf.TEST_METRICS.read_text(encoding="utf-8"))["test"]
        df = [d for d in at.tabs[4].dataframe if "AP@0.5" in d.value.columns][0].value
        self.assertEqual(df.defect.tolist(), list(tm["per_class"]))
        np.testing.assert_allclose(df["AP@0.5"].to_numpy(), [v["AP50"] for v in tm["per_class"].values()])
        np.testing.assert_allclose(df["recall"].to_numpy(), [v["recall"] for v in tm["per_class"].values()])
        m = {x.label: x.value for x in at.tabs[4].metric}
        self.assertEqual(m["Test mAP@0.5"], f"{tm['mAP50']:.2%}")
        self.assertEqual(m["Test mAP@0.5:0.95"], f"{tm['mAP50_95']:.2%}")

    def test_tab_renders_example_and_slider_filters(self):
        at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.tabs[4].label, "Image Defect Detection")
        tab = at.tabs[4]
        m = {x.label: x.value for x in tab.metric}
        self.assertIn("Test mAP@0.5", m)
        stem = at.selectbox(key="img_example").value
        model = inf.load_detector()
        im = inf.read_image(PROCESSED_ROOT / "images" / "test" / f"{stem}.jpg")
        expected = inf.filter_conf(inf.detect(model, im), inf.DEFAULT_CONF)
        self.assertEqual(int(m["Detections"]), len(expected))
        for c in CLASS_NAMES:
            self.assertEqual(int(m[c.capitalize()]), int((expected.class_name == c).sum()))
        at.slider(key="img_conf").set_value(0.9).run()
        self.assertFalse(at.exception, at.exception)
        m2 = {x.label: x.value for x in at.tabs[4].metric}
        self.assertLessEqual(int(m2["Detections"]), int(m["Detections"]))

    @unittest.skipUnless((ROOT / "results" / "reliability" / "image" / "image_reliability_model.joblib").exists(),
                         "image reliability artifact not available")
    def test_trust_panel_matches_reliability_layer(self):
        from src.reliability import image_runtime as ir
        at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        stem = at.selectbox(key="img_example").value
        model = inf.load_detector()
        dets, emb = ir.detect_with_embedding(model, inf.read_image(PROCESSED_ROOT / "images" / "test" / f"{stem}.jpg"))
        a = ir.ImageReliability.load().assess(dets, emb)
        m = {x.label: x.value for x in at.tabs[4].metric}
        self.assertEqual(m["Inspection Priority Score"], f"{a['ips']:.0f} / 100")
        self.assertEqual(m["Novelty distance"], f"{a['novelty_distance']:.1f}")
        df = [d for d in at.tabs[4].dataframe if "calibrated confidence" in d.value.columns][0].value
        self.assertTrue(((df["calibrated confidence"] > 0) & (df["calibrated confidence"] < 1)).all())
        self.assertEqual(len(df), int(m["Detections"]))

    @unittest.skipUnless((ROOT / "results" / "reliability" / "image" / "image_scores_test.csv").exists(),
                         "image reliability results not available")
    def test_review_queue_opens_image_in_detection_tab(self):
        import pandas as pd
        at = self._app()
        at.session_state["nav"] = "Trust & Reliability"
        at.run()
        self.assertFalse(at.exception, at.exception)
        q = pd.read_csv(ROOT / "results" / "reliability" / "image" / "image_scores_test.csv").sort_values("ips", ascending=False)
        pol = pd.read_csv(ROOT / "results" / "reliability" / "image" / "policy_results.csv")
        p = pol[(pol.split == "test") & (pol.scope == "all")].iloc[0]
        m = {x.label: x.value for x in at.tabs[5].metric}
        self.assertEqual(m["Automated coverage (test)"], f"{p.coverage:.2%}")
        self.assertEqual(at.selectbox(key="rel_queue_pick").value, q.stem.iloc[0])
        at.button(key="rel_open_image").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.session_state["nav"], "Image Defect Detection")
        self.assertEqual(at.selectbox(key="img_example").value, q.stem.iloc[0])
        self.assertTrue(any(x.label == "Inspection Priority Score" for x in at.tabs[4].metric))

    def test_missing_reliability_artifact_shows_notice(self):
        from unittest import mock
        from src.reliability import image_runtime as ir
        import streamlit as st
        st.cache_resource.clear()
        try:
            missing = ir.ReliabilityUnavailable("Reliability model not found (no_such_artifact.joblib).")
            with mock.patch.object(ir.ImageReliability, "load", side_effect=missing):
                at = self._app().run()
            self.assertFalse(at.exception, at.exception)
            self.assertTrue(any("Reliability assessment unavailable" in i.value for i in at.tabs[4].info))
            self.assertNotIn("Inspection Priority Score", {x.label for x in at.tabs[4].metric})
            self.assertIn("Detections", {x.label for x in at.tabs[4].metric})      # detection still works
        finally:
            st.cache_resource.clear()

    def test_upload_mode_without_file_shows_instruction(self):
        at = self._app().run()
        at.segmented_control(key="img_source").set_value("Upload an image").run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("Upload a weld-bead image" in i.value for i in at.tabs[4].info))


if __name__ == "__main__":
    unittest.main()
