"""Tests for the real-data dashboard. Run: python -m unittest discover -s tests -v

Checks that every number the dashboard shows is loaded from the saved files (compared here with the
saved text reports and CSVs, not with hard-coded values), that raw windows are read safely, that
missing files and missing model artifacts are handled without misleading output, and that the app
runs headlessly in both modes.
"""

import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.dashboard import data as dd  # noqa: E402
from src.dashboard import raw_windows as rw  # noqa: E402

HAVE_RESULTS = all(dd.path(k).exists() for k in ("features_14", "feat_agg", "ss_compare", "run_summary"))
HAVE_RAW = config.REAL_CSV_PATH.exists()


def report_int(path: Path, pattern: str) -> int:
    m = re.search(pattern, path.read_text(encoding="utf-8"))
    assert m, f"pattern {pattern!r} not found in {path.name}"
    return int(m.group(1).replace(",", ""))


def write_tiny_csv(path: Path, rows: list[tuple[int, int, int]]) -> np.ndarray:
    """A small CSV with the real header layout; returns the sample values written."""
    header = ["label", "exp_id", "welding_run_id"] + [f"I_{i:03d}" for i in range(200)] + \
             [f"V_{i:03d}" for i in range(200)]
    rng = np.random.default_rng(0)
    vals = rng.normal(100, 10, size=(len(rows), 400))
    lines = [",".join(header)] + [",".join([str(a), str(b), str(c)] + [repr(float(v)) for v in vals[i]])
                                  for i, (a, b, c) in enumerate(rows)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return vals


class TestRawWindows(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.csv = self.tmp / "tiny.csv"
        self.rows = [(-1, 1, 2), (0, 1, 2), (1, 2, 5)]
        self.vals = write_tiny_csv(self.csv, self.rows)
        self.idx, self.meta = self.tmp / "off.npy", self.tmp / "off.json"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_index_and_read(self):
        before = self.csv.read_bytes()
        off = rw.load_row_index(self.csv, self.idx, self.meta)
        self.assertEqual(len(off), 3)
        for r, (lab, exp, run) in enumerate(self.rows):
            w = rw.read_window(r, off, {"label": lab, "exp_id": exp, "welding_run_id": run}, self.csv)
            self.assertEqual((w.label, w.exp_id, w.welding_run_id), (lab, exp, run))
            np.testing.assert_allclose(w.current, self.vals[r, :200])
            np.testing.assert_allclose(w.voltage, self.vals[r, 200:])
        self.assertEqual(self.csv.read_bytes(), before, "raw CSV must never be modified")

    def test_metadata_mismatch_rejected(self):
        off = rw.load_row_index(self.csv, self.idx, self.meta)
        with self.assertRaises(rw.RawDataError):
            rw.read_window(0, off, {"label": 1, "exp_id": 1, "welding_run_id": 2}, self.csv)
        with self.assertRaises(rw.RawDataError):
            rw.read_window(3, off, None, self.csv)

    def test_stale_index_rebuilt(self):
        rw.load_row_index(self.csv, self.idx, self.meta)
        write_tiny_csv(self.csv, self.rows + [(0, 3, 1)])          # file changed -> signature differs
        off = rw.load_row_index(self.csv, self.idx, self.meta)
        self.assertEqual(len(off), 4)
        self.assertEqual(rw.read_window(3, off, None, self.csv).exp_id, 3)

    def test_missing_csv(self):
        with self.assertRaises(rw.RawDataError):
            rw.load_row_index(self.tmp / "nope.csv", self.idx, self.meta)

    @unittest.skipUnless(HAVE_RAW and HAVE_RESULTS, "real dataset not available")
    def test_real_rows_match_processed_features(self):
        off = rw.load_row_index()
        f = pd.read_parquet(dd.path("features_14"))
        for r in (0, 5000, 181017, len(f) - 1):
            m = f.iloc[r]
            w = rw.read_window(r, off, m[["label", "exp_id", "welding_run_id"]].to_dict())
            self.assertAlmostEqual(w.current.mean(), m.current_mean, places=6)
            self.assertAlmostEqual(w.voltage.std(), m.voltage_std, places=6)
            self.assertAlmostEqual(float(np.median(w.voltage)), m.voltage_median, places=6)


@unittest.skipUnless(HAVE_RESULTS, "saved real-data results not available")
class TestLoadersMatchSavedReports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = dd.window_index()

    def test_dataset_overview(self):
        ov = dd.dataset_overview(self.idx)
        rep = config.REAL_EXTRACTION_REPORT_PATH
        self.assertEqual(ov["total"], report_int(rep, r"Total rows processed:\s+([\d,]+)"))
        self.assertEqual(ov["unlabelled"], report_int(rep, r"-1 \(unlabelled\):\s+([\d,]+)"))
        self.assertEqual(ov["bad"], report_int(rep, r"0 \(bad\):\s+([\d,]+)"))
        self.assertEqual(ov["good"], report_int(rep, r"1 \(good\):\s+([\d,]+)"))
        self.assertEqual(ov["runs"], report_int(rep, r"\(exp_id, welding_run_id\):\s+(\d+)"))
        self.assertEqual(ov["experiments"], report_int(rep, r"Unique experiments \(exp_id\):\s+(\d+)"))
        self.assertEqual(ov["sample_rate_hz"], config.REAL_SAMPLE_RATE_HZ)
        self.assertAlmostEqual(ov["window_ms"], 2.0)

    def test_per_experiment_matches_saved_distribution(self):
        t = dd.per_experiment_labels(self.idx)
        saved = pd.read_csv(config.RESULTS_DIR / "real_data_baselines" / "experiment_distribution.csv").set_index("exp_id")
        np.testing.assert_array_equal(t["Unlabelled"].to_numpy(), saved["unlabelled_-1"].to_numpy())
        np.testing.assert_array_equal(t["Bad"].to_numpy(), saved["bad_0"].to_numpy())
        np.testing.assert_array_equal(t["Good"].to_numpy(), saved["good_1"].to_numpy())
        np.testing.assert_array_equal(t["Runs"].to_numpy(), saved["unique_runs"].to_numpy())

    def test_run_composition_matches_run_level_report(self):
        comp = dd.run_composition(self.idx)
        rep = config.RESULTS_DIR / "real_data_run_level" / "run_level_report.txt"
        self.assertEqual(int((comp.composition == "Mixed (bad and good)").sum()),
                         report_int(rep, r"mixed-label runs:\s+(\d+)"))
        self.assertEqual(int((comp.composition == "Unlabelled only").sum()),
                         report_int(rep, r"unlabelled-only runs:\s+(\d+)"))

    def test_confusion_sums_match_pooled(self):
        folds, agg = dd.supervised_folds(), dd.supervised_aggregate()
        for _, a in agg.iterrows():
            cm = dd.confusion(folds[(folds.feature_set == a.feature_set) & (folds.model == a.model)])
            self.assertEqual(cm.tolist(), [[a.tn_bad_as_bad, a.fp_bad_as_good], [a.fn_good_as_bad, a.tp_good_as_good]])

    def test_prediction_concentration_matches_report(self):
        conc = dd.prediction_concentration(dd.run_summary()).set_index("model").pct_runs_concentrated
        text = (config.RESULTS_DIR / "real_data_run_level" / "run_level_report.txt").read_text(encoding="utf-8")
        for m in dd.MODELS:
            pct = float(re.search(rf"{m}\s*:\s*([\d.]+)% of labelled runs", text).group(1))
            self.assertAlmostEqual(round(conc[m], 1), pct)

    def test_semi_supervised_deltas_consistent(self):
        cmp, agg, d = dd.ss_compare(), dd.ss_aggregate(), dd.ss_fold_deltas()
        for _, r in cmp.iterrows():
            sup = agg[(agg.method == "Supervised") & (agg.fraction_pct == r.fraction_pct)].pooled_balanced_accuracy.iloc[0]
            slf = agg[(agg.method == "Self-training") & (agg.fraction_pct == r.fraction_pct)].pooled_balanced_accuracy.iloc[0]
            self.assertAlmostEqual(slf - sup, r.pooled_balanced_accuracy_delta, places=6)
        self.assertEqual(len(d), 16)
        self.assertTrue(np.isfinite(d.delta_balanced_accuracy).all())

    def test_block_status_matches_extraction_report(self):
        t = dd.block_label_status()
        rep = (config.RESULTS_DIR / "real_data_multiwindow" / "feature_extraction_report.txt").read_text(encoding="utf-8")
        for name in ("bad", "good", "mixed", "unlabelled"):
            n = int(re.search(rf"'{name}': (\d+)", rep).group(1))
            self.assertEqual(int(t.loc["All experiments", name.capitalize()]), n)

    def test_heldout_predictions_cover_every_window(self):
        hp = dd.heldout_predictions()
        self.assertEqual(len(hp), 2 * len(self.idx))
        lr = hp[hp.model == "Logistic Regression"].sort_values("row")
        self.assertTrue((lr.exp_id.to_numpy() == lr.test_experiment.to_numpy()).all(),
                        "every prediction must come from the fold that held out the window's experiment")

    def test_heldout_rows_align_with_window_index(self):
        """The `row` key of the saved predictions must point at the same window as the dashboard's index."""
        hp = dd.heldout_predictions()
        self.assertFalse(hp.duplicated(["row", "model"]).any())
        np.testing.assert_array_equal(self.idx.index.to_numpy(), self.idx.row.to_numpy())
        for m in dd.MODELS:
            j = self.idx.merge(hp[hp.model == m], on="row", suffixes=("", "_hp"), validate="one_to_one")
            self.assertEqual(len(j), len(self.idx))
            self.assertTrue((j.exp_id == j.exp_id_hp).all() and (j.welding_run_id == j.welding_run_id_hp).all()
                            and (j.label == j.label_hp).all())
            # y_pred encoding: 0 = bad when P(bad) >= 0.5 (same encoding as the real labels)
            np.testing.assert_array_equal(j.y_pred.to_numpy(), np.where(j.p_bad >= 0.5, 0, 1))


class TestHeldoutPredictionIntegrity(unittest.TestCase):
    def setUp(self):
        self.meta = pd.Series({"row": 7, "label": -1, "exp_id": 2, "welding_run_id": 4})
        self.ok = pd.DataFrame({"row": [7, 7], "model": dd.MODELS, "test_experiment": [2, 2], "exp_id": [2, 2],
                                "welding_run_id": [4, 4], "label": [-1, -1], "y_pred": [0, 1], "p_bad": [0.8, 0.3]})

    def test_valid(self):
        self.assertIsNone(dd.heldout_prediction_problem(self.ok, self.meta))

    def test_rejections(self):
        cases = {
            "empty": self.ok.iloc[0:0],
            "duplicate": pd.concat([self.ok, self.ok.iloc[[0]]]),
            "wrong label": self.ok.assign(label=[0, 0]),
            "wrong run": self.ok.assign(welding_run_id=[5, 5]),
            "wrong fold": self.ok.assign(test_experiment=[1, 1]),
            "bad values": self.ok.assign(p_bad=[1.5, 0.3]),
        }
        for name, preds in cases.items():
            self.assertIsNotNone(dd.heldout_prediction_problem(preds, self.meta), name)


class TestMissingFilesAndArtifacts(unittest.TestCase):
    def test_missing_csv_raises_clear_error(self):
        with mock.patch.dict(dd.SOURCES, {"ss_compare": ROOT / "results" / "does_not_exist.csv"}):
            with self.assertRaises(dd.DashboardDataError) as cm:
                dd.ss_compare()
            self.assertIn("Missing saved file", str(cm.exception))

    def test_no_real_model_artifact_and_synthetic_never_counted(self):
        empty = Path(tempfile.mkdtemp())
        try:
            with mock.patch.object(dd, "REAL_MODEL_DIR", empty / "real_data_models"):
                s = dd.real_model_artifact_status()
            self.assertFalse(s["available"])
            self.assertEqual(s["real_artifacts"], [])
        finally:
            shutil.rmtree(empty, ignore_errors=True)

    def test_real_artifact_detected_when_present(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "lr.joblib").write_bytes(b"x")
            with mock.patch.object(dd, "REAL_MODEL_DIR", d):
                self.assertTrue(dd.real_model_artifact_status()["available"])
        finally:
            shutil.rmtree(d, ignore_errors=True)


def pct(v: float) -> str:
    return f"{v:.2%}"


@unittest.skipUnless(HAVE_RESULTS and dd.path("final_model").exists(), "saved results / demo model not available")
class TestRealDashboardApp(unittest.TestCase):
    """Headless runs of the four signal sections; displayed values are compared with the saved files.

    Tabs are lazy (only the selected one executes), so each test first selects its section through the
    tab widget's session-state key, exactly as a click on the tab would.
    """

    SECTIONS = ["Overview", "Signal Explorer", "Model Performance", "Quality Prediction Demo"]

    def _app(self, section: str | None = None):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        st.cache_data.clear()
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
        if section is not None:
            at.session_state["nav"] = section
        return at

    @staticmethod
    def _metrics(block) -> dict:
        return {m.label: m.value for m in block.metric}

    @classmethod
    def setUpClass(cls):
        from src import final_model as fm
        cls.fm = fm
        cls.idx = dd.window_index()
        cls.comb = dd.combined_features()
        cls.art = fm.load_artifact()
        cls.held = dd.heldout_lr46()
        cls.agg = dd.supervised_aggregate().set_index(["features", "model"]).pooled_balanced_accuracy

    def test_overview_values_match_saved_files(self):
        at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual([t.label for t in at.tabs][:4], self.SECTIONS)
        m = self._metrics(at.tabs[0])
        ov = dd.dataset_overview(self.idx)
        self.assertEqual(m["Recorded windows"], f"{ov['total']:,}")
        self.assertEqual(m["Welding runs"], str(ov["runs"]))
        self.assertEqual(m["Labelled windows"], f"{ov['labelled']:,}")
        self.assertEqual(m["Logistic Regression · 46 features"], pct(self.agg[("46 features", "Logistic Regression")]))
        self.assertEqual(m["Logistic Regression · 46 features"], "71.48%")      # value stated in the final report
        self.assertEqual(m["Random Forest · 46 features"], "61.90%")
        # both branches have equal headline weight; self-training is a finding, not a headline card
        self.assertNotIn("Self-training vs supervised", m)
        tm_path = ROOT / "results" / "image_detection" / "final_test_evaluation" / "test_metrics.json"
        if tm_path.exists():
            import json
            t = json.loads(tm_path.read_text(encoding="utf-8"))["test"]
            self.assertEqual(m["Test mAP@0.5"], pct(t["mAP50"]))
            self.assertEqual(m["Test mAP@0.5:0.95"], pct(t["mAP50_95"]))
        text = " ".join(md.value for md in at.tabs[0].markdown)
        self.assertIn("did **not** meaningfully", text)
        self.assertIn("never combined", " ".join(c.value for c in at.tabs[0].caption))
        self.assertIn("Limitations.", text)
        self.assertTrue(any("Leave-One-Experiment-Out" in c.value for c in at.tabs[0].caption))
        self.assertFalse(any("synthetic" in str(k).lower() for k in self._metrics(at)))

    def test_model_performance_values_match_saved_files(self):
        at = self._app("Model Performance").run()
        self.assertFalse(at.exception, at.exception)
        tab = at.tabs[2]
        m = self._metrics(tab)
        for feat in ("14 features", "46 features"):
            for model in dd.MODELS:
                short = {"Logistic Regression": "LR", "Random Forest": "RF"}[model]
                self.assertEqual(m[f"{short} · {feat}"], pct(self.agg[(feat, model)]))
        sup = dd.ss_compare().set_index("fraction_pct").pooled_balanced_accuracy_sup
        text = " ".join(md.value for md in tab.markdown)
        self.assertIn("no meaningful improvement", text)
        self.assertIn("Leave-One-Experiment-Out", text)
        caps = " ".join(c.value for c in tab.caption)
        self.assertIn(f"{pct(sup[10])} with 10% of labels and {pct(sup[100])} with 100%", caps)
        self.assertIn("not comparable", caps)          # block level kept separate from window level
        ba = dd.block_aggregate()
        df = [d for d in tab.dataframe if "approach" in d.value.columns][0].value
        np.testing.assert_allclose(df["balanced accuracy"].to_numpy(), ba.pooled_balanced_accuracy.to_numpy())

    def test_signal_explorer_filter_and_window(self):
        comp = dd.run_composition(self.idx)
        exp3 = comp[comp.exp_id == 3]
        no_bad = int(exp3[exp3.bad == 0].welding_run_id.min())
        with_bad = int(exp3[exp3.bad > 0].welding_run_id.min())
        at = self._app("Signal Explorer").run()
        at.selectbox(key="sig_exp").set_value(3).run()
        at.selectbox(key="sig_run").set_value(no_bad).run()
        at.segmented_control(key="sig_lab").set_value("Bad").run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("has no windows labelled bad" in i.value for i in at.tabs[1].info))
        at.selectbox(key="sig_run").set_value(with_bad).run()
        self.assertFalse(at.exception, at.exception)
        if HAVE_RAW:                                   # context line replaced the four context cards
            text = " ".join(md.value for md in at.tabs[1].markdown)
            self.assertIn("recorded label **Bad**", text)

    def _expected(self, row: int):
        return self.fm.predict(self.art, self.comb.iloc[[row]]).iloc[0]

    def test_demo_unlabelled_window_cannot_be_verified(self):
        at = self._app("Quality Prediction Demo").run()   # default: experiment 1, first run, first window
        self.assertFalse(at.exception, at.exception)
        run = int(dd.run_composition(self.idx).query("exp_id == 1").welding_run_id.min())
        first = self.idx[(self.idx.exp_id == 1) & (self.idx.welding_run_id == run)].sort_values("pos_in_run").iloc[0]
        self.assertEqual(int(first.label), -1, "fixture assumption: default window is unlabelled")
        tab = at.tabs[3]
        m = self._metrics(tab)
        exp = self._expected(int(first.row))
        self.assertEqual(m["Model prediction"], exp.predicted_name)
        self.assertEqual(m["P(Bad)"], f"{exp.p_bad:.1%}")
        self.assertNotIn("P(Good)", m)                 # redundant card removed: P(Good) = 1 - P(Bad), shown in help
        self.assertAlmostEqual(exp.p_good, 1 - exp.p_bad)
        self.assertEqual(m["Recorded label"], "Unlabelled")
        self.assertTrue(any("cannot be verified" in i.value for i in tab.info))
        self.assertFalse(tab.success or [w for w in tab.warning if "recorded label" in w.value])
        text = " ".join(s.value for s in tab.subheader)
        self.assertIn("Interactive prediction on recorded welding data", text)
        self.assertNotIn("live", text.lower())

    def test_demo_labelled_window_uses_saved_model(self):
        run = int(dd.run_composition(self.idx).query("exp_id == 1 and bad > 0").welding_run_id.min())
        target = self.idx[(self.idx.exp_id == 1) & (self.idx.welding_run_id == run) & (self.idx.label == 0)] \
            .sort_values("pos_in_run").iloc[0]
        at = self._app("Quality Prediction Demo").run()
        at.selectbox(key="pred_run").set_value(run).run()
        at.segmented_control(key="pred_lab").set_value("Bad").run()
        self.assertFalse(at.exception, at.exception)
        tab = at.tabs[3]
        m = self._metrics(tab)
        exp = self._expected(int(target.row))
        self.assertEqual(m["Model prediction"], exp.predicted_name)
        self.assertEqual(m["P(Bad)"], f"{exp.p_bad:.1%}")
        self.assertEqual(m["Recorded label"], "Bad")
        self.assertFalse(any("cannot be verified" in i.value for i in tab.info))
        self.assertTrue(any("not evidence of accuracy" in c.value for c in tab.caption))
        h = self.held.iloc[int(target.row)]
        self.assertEqual(m["Held-out check"], dd.LABEL_NAMES[int(h.y_pred)])
        self.assertTrue(any("without experiment 1" in c.value for c in tab.caption))
        if HAVE_RAW:
            self.assertTrue(any("raw CSV samples" in c.value for c in tab.caption))

    def test_missing_model_shows_notice_not_crash(self):
        import streamlit as st
        st.cache_resource.clear()
        try:
            with mock.patch.dict(dd.SOURCES, {"final_model": ROOT / "results" / "no_model.joblib"}):
                at = self._app("Quality Prediction Demo").run()
            self.assertFalse(at.exception, at.exception)
            self.assertTrue(any("Saved model not found" in w.value for w in at.tabs[3].warning))
            self.assertNotIn("Model prediction", self._metrics(at.tabs[3]))
        finally:
            st.cache_resource.clear()

    def test_missing_result_file_shows_notice_not_crash(self):
        with mock.patch.dict(dd.SOURCES, {"ss_compare": ROOT / "results" / "does_not_exist.csv"}):
            at = self._app().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("Missing saved file" in w.value for w in at.warning))

    def test_synthetic_prototype_mode_separate(self):
        at = self._app().run()
        at.radio(key="mode").set_value("Synthetic prototype (archived)").run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("SYNTHETIC PROTOTYPE" in e.value for e in at.error))

    def test_lazy_tabs_run_only_the_selected_section(self):
        """Inactive sections must not execute: their expensive calls are made to fail if reached."""
        import contextlib
        from src.dashboard import raw_windows as rw
        boom = AssertionError("inactive section executed")
        with contextlib.ExitStack() as stack:
            for target, name in [(rw, "read_windows"), (rw, "read_window"), (self.fm, "predict"),
                                 (dd, "block_aggregate"), (dd, "within_runs")]:     # signal / demo / performance only
                stack.enter_context(mock.patch.object(target, name, side_effect=boom))
            try:
                from src.image_detection import inference as inf                    # image tab only
                stack.enter_context(mock.patch.object(inf, "detect", side_effect=boom))
            except ImportError:
                pass
            at = self._app().run()                        # Overview only
        self.assertFalse(at.exception, at.exception)
        self.assertEqual([t.label for t in at.tabs][:4], self.SECTIONS)
        self.assertTrue(at.tabs[0].metric)
        for i in range(1, 6):
            self.assertEqual(len(list(at.tabs[i].metric)), 0, f"tab {i} rendered while inactive")
        with mock.patch.object(dd, "block_aggregate", side_effect=boom), \
                mock.patch.object(self.fm, "predict", side_effect=boom):
            at = self._app("Signal Explorer").run()       # Signal Explorer only: no performance / demo code
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(list(at.tabs[0].metric)), 0)
        self.assertTrue(any(s.value == "Signal Explorer" for s in at.tabs[1].subheader))

    @unittest.skipUnless((ROOT / "results" / "reliability" / "signal" / "window_reliability.parquet").exists(),
                         "signal reliability results not available")
    def test_demo_shows_heldout_trust_assessment(self):
        at = self._app("Quality Prediction Demo").run()
        self.assertFalse(at.exception, at.exception)
        run = int(dd.run_composition(self.idx).query("exp_id == 1").welding_run_id.min())
        first = self.idx[(self.idx.exp_id == 1) & (self.idx.welding_run_id == run)].sort_values("pos_in_run").iloc[0]
        wr = pd.read_parquet(ROOT / "results" / "reliability" / "signal" / "window_reliability.parquet").iloc[int(first.row)]
        m = self._metrics(at.tabs[3])
        self.assertEqual(m["Inspection Priority Score (held-out)"], f"{wr.ips:.0f} / 100")
        self.assertEqual(m["Decision confidence (held-out)"], f"{wr.confidence:.1%}")
        self.assertEqual(m["Model prediction"], self._expected(int(first.row)).predicted_name)   # demo unchanged

    @unittest.skipUnless((ROOT / "results" / "reliability" / "signal" / "summary.json").exists(),
                         "signal reliability results not available")
    def test_trust_tab_signal_values_match_files(self):
        at = self._app("Trust & Reliability")
        at.session_state["rel_branch"] = "Signal branch"
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.tabs[5].label, "Trust & Reliability")
        pol = pd.read_csv(ROOT / "results" / "reliability" / "signal" / "policy_results.csv")
        p = pol[pol.scope == "pooled"].iloc[0]
        m = self._metrics(at.tabs[5])
        self.assertEqual(m["Automated coverage"], pct(p.coverage))
        self.assertEqual(m["Error rate: all → automated"], f"{p.risk_all:.1%} → {p.risk_accepted:.1%}")
        text = " ".join(md.value for md in at.tabs[5].markdown)
        self.assertIn("Research question", text)
        self.assertIn("not a validated weld-severity score", text)
        for i in range(5):
            self.assertEqual(len(list(at.tabs[i].metric)), 0, f"tab {i} rendered while inactive")

    def test_selections_survive_switching_tabs(self):
        run = int(dd.run_composition(self.idx).query("exp_id == 2").welding_run_id.max())
        at = self._app("Signal Explorer").run()
        at.selectbox(key="sig_exp").set_value(2).run()
        at.selectbox(key="sig_run").set_value(run).run()
        at.session_state["nav"] = "Overview"
        at.run()
        at.session_state["nav"] = "Signal Explorer"
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.selectbox(key="sig_exp").value, 2)
        self.assertEqual(at.selectbox(key="sig_run").value, run)
        self.assertFalse(at.warning, [w.value for w in at.warning])




if __name__ == "__main__":
    unittest.main()
