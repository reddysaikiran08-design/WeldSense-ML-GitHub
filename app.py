"""WeldSense-ML dashboard — six sections: Overview, Signal Explorer, Model Performance,
Quality Prediction Demo (signal branch), Image Defect Detection (independent image branch) and
Trust & Reliability (reliability layer, evaluated for each branch separately).
The archived synthetic prototype is a separate sidebar mode.

All research numbers are read from the saved result files in results/. The prediction demo runs the
saved final model (results/real_data_models/) on recorded windows of the real dataset; that model is
never used to compute evaluation metrics.

Tabs are lazy: only the selected section runs on each rerun (st.tabs with on_change="rerun").

Run from the project root:
    python -m streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import final_model as fm
from src.dashboard import charts as ch
from src.dashboard import data as dd
from src.dashboard import raw_windows as rw
from src.dashboard import reliability_data as rd
from src.dashboard import theme as th
from src.reliability import policy as rp

st.set_page_config(page_title="WeldSense-ML — Welding Quality Analytics", page_icon="⚡", layout="wide")
th.inject()

REAL_MODE, SYN_MODE = "Real welding data", "Synthetic prototype (archived)"
SECTIONS = ["Overview", "Signal Explorer", "Model Performance", "Quality Prediction Demo", "Image Defect Detection",
            "Trust & Reliability"]
LABEL_OPTIONS = ["All", "Bad", "Good", "Unlabelled"]
LABEL_CODE = {"Bad": 0, "Good": 1, "Unlabelled": -1}
F46 = "original_plus_advanced"
SIGNAL_BRANCH = "Signal branch · recorded current & voltage"
IMAGE_BRANCH = "Image branch · LoHi-WELD weld-bead images"

# Widgets inside a lazy tab are not rendered while another tab is open, and Streamlit would drop their
# state. Re-saving the values keeps each section's selections when the user switches tabs and back.
# (File uploads cannot be set through session state and are excluded.)
_PERSIST_PREFIXES, _NO_PERSIST = ("sig_", "pred_", "img_", "syn_", "rel_"), {"img_upload"}
for _k in list(st.session_state.keys()):
    if isinstance(_k, str) and _k.startswith(_PERSIST_PREFIXES) and _k not in _NO_PERSIST:
        st.session_state[_k] = st.session_state[_k]


# --------------------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="Loading window metadata...")
def load_index():
    return dd.window_index()


@st.cache_resource(show_spinner="Loading processed features...")
def load_combined():
    return dd.combined_features()


@st.cache_resource(show_spinner="Indexing raw CSV rows (one-off, read-only)...")
def load_offsets():
    return rw.load_row_index()


@st.cache_resource(show_spinner="Loading the saved model...")
def load_model():
    return fm.load_artifact(dd.path("final_model"))


@st.cache_resource(show_spinner=False)
def load_heldout46():
    return dd.heldout_lr46()


@st.cache_resource(show_spinner="Loading the image defect detector...")
def load_detector():
    from src.image_detection import inference as inf
    return inf.load_detector()


@st.cache_data(show_spinner=False)
def load_test_examples():
    """Test-split images of the prepared LoHi-WELD dataset (for the demo when nothing is uploaded)."""
    from src.image_detection.config import PROCESSED_ROOT
    man = pd.read_csv(PROCESSED_ROOT / "manifest.csv")
    return man[man.split == "test"].sort_values(["resolution", "stem"])[["stem", "resolution", "n_boxes"]]


@st.cache_data(show_spinner=False)
def load_image_test_metrics():
    import json
    from src.image_detection.inference import TEST_METRICS
    return json.loads(TEST_METRICS.read_text(encoding="utf-8")) if TEST_METRICS.exists() else None


@st.cache_data(show_spinner=False)
def load_image_dataset_summary():
    """Image / box counts per split of the prepared LoHi-WELD dataset (manifest.csv), or None."""
    try:
        from src.image_detection.config import PROCESSED_ROOT
        man = pd.read_csv(PROCESSED_ROOT / "manifest.csv")
    except (ImportError, OSError):
        return None
    t = (man.groupby("split").agg(images=("stem", "size"), high_res=("resolution", lambda r: int((r == "high").sum())),
                                  low_res=("resolution", lambda r: int((r == "low").sum())), boxes=("n_boxes", "sum"))
         .reindex(["train", "val", "test"]).reset_index()
         .rename(columns={"high_res": "high resolution", "low_res": "low resolution", "boxes": "defect boxes"}))
    return {"images": int(len(man)), "boxes": int(man.n_boxes.sum()), "table": t}


@st.cache_data(show_spinner=False, max_entries=32)
def run_detection(key: str, _data: bytes):
    """Detections at the low base confidence + the 512-d backbone embedding for one image (cached by the
    image's SHA-256 `key`). The detections are exactly those of inference.detect (unchanged call)."""
    from src.image_detection import inference as inf
    from src.reliability.image_runtime import detect_with_embedding
    model = load_detector()
    return detect_with_embedding(model, inf.read_image(_data))


@st.cache_resource(show_spinner=False)
def load_image_reliability():
    """The validation-fitted image reliability layer, or the reason it is unavailable."""
    from src.reliability.image_runtime import ImageReliability, ReliabilityUnavailable
    try:
        return ImageReliability.load(), None
    except ReliabilityUnavailable as exc:
        return None, str(exc)


@st.cache_resource(show_spinner="Loading reliability results...")
def load_window_reliability():
    return rd.window_reliability()


@st.cache_data(show_spinner=False)
def load_rel(branch: str, name: str):
    return rd.summary(branch) if name == "summary" else rd.csv(branch, name)


@st.cache_data(show_spinner=False)
def load(fn_name: str):
    return getattr(dd, fn_name)()


@st.cache_data(show_spinner=False)
def load_csv(key: str):
    return dd.read_csv(key)


@st.cache_data(show_spinner=False)
def run_composition_cached():
    return dd.run_composition(load_index())


def guarded(fn, *args, what: str = "this section"):
    """Run a loader; on a missing/unreadable file show a short notice instead of crashing."""
    try:
        return fn(*args)
    except (dd.DashboardDataError, rw.RawDataError, fm.ModelArtifactError, FileNotFoundError, OSError) as exc:
        st.warning(f"Cannot show {what}: {exc}", icon="📁")
        return None


def pct(v: float) -> str:
    return f"{v:.2%}"


def pct_style(df: pd.DataFrame, cols) -> dict:
    return {c: "{:.2%}" for c in cols if c in df.columns}


def detector_weights_present() -> bool:
    try:
        from src.image_detection.inference import DEFAULT_WEIGHTS
    except ImportError:                                            # pragma: no cover
        return False
    return DEFAULT_WEIGHTS.exists()


# --------------------------------------------------------------------------- window picker
def window_picker(idx: pd.DataFrame, key: str):
    comp = run_composition_cached()
    c1, c2, c3 = st.columns([1, 2, 1.3])
    exp = c1.selectbox("Experiment", sorted(idx.exp_id.unique()), key=f"{key}_exp",
                       format_func=lambda e: f"Experiment {e}")
    runs = comp[comp.exp_id == exp].sort_values("welding_run_id")
    names = {int(r.welding_run_id): f"Run {r.welding_run_id} · {r.windows:,} windows · {r.composition}"
             for r in runs.itertuples()}
    run = c2.selectbox("Welding run", list(names), key=f"{key}_run", format_func=names.get)
    lab = c3.segmented_control("Windows labelled", LABEL_OPTIONS, default="All", key=f"{key}_lab") or "All"
    run_df = idx[(idx.exp_id == exp) & (idx.welding_run_id == run)].sort_values("pos_in_run")
    cand = run_df if lab == "All" else run_df[run_df.label == LABEL_CODE[lab]]
    if cand.empty:
        st.info(f"Run {run} of experiment {exp} has no windows labelled {lab.lower()}. Choose another filter.")
        return run_df, None
    k = st.slider(f"Recorded window ({len(cand):,} available)", 1, len(cand), 1, key=f"{key}_k_{exp}_{run}_{lab}") \
        if len(cand) > 1 else 1
    return run_df, int(cand.iloc[k - 1].pos_in_run)


# =========================================================================== 1. Overview
def section_overview():
    th.eyebrow("Project overview")
    st.subheader("WeldSense-ML · weld quality inspection with machine learning")
    st.caption("Two independent inspection approaches — electrical signals and weld-bead images — each on its own "
               "dataset, with a shared reliability layer that flags results for human review. Research prototype on "
               "recorded data.")
    idx = guarded(load_index, what="the dataset overview")
    if idx is None:
        return
    ov = dd.dataset_overview(idx)
    hl = guarded(load, "headline_results", what="headline results")
    tm = load_image_test_metrics()
    folds = guarded(load, "supervised_folds", what="per-experiment results")
    ws = guarded(load_csv, "within_summary", what="within-run summary")
    imgs = load_image_dataset_summary()

    b1, b2 = st.columns(2, gap="medium")
    with b1, st.container(border=True, key="ws_branch_signal"):
        th.label("Branch 1 · Electrical signal analysis")
        st.markdown("**Is this weld window good or bad?**")
        st.caption(f"Current and voltage recorded during welding, cut into 2 ms windows → 46 extracted features → "
                   f"good / bad classifier. {ov['total']:,} windows · {ov['experiments']} experiments · "
                   f"{ov['runs']} welding runs (Zenodo).")
        if hl is not None:
            with st.container(key="ws_hero_overview_sig"):
                c = st.columns(2)
                c[0].metric("Logistic Regression · 46 features", pct(hl["lr46"]), border=True,
                            help="Window-level pooled balanced accuracy, leave-one-experiment-out. Primary baseline.")
                c[1].metric("Random Forest · 46 features", pct(hl["rf46"]), border=True,
                            help="Window-level pooled balanced accuracy, leave-one-experiment-out.")
            st.caption("Balanced accuracy on unseen experiments (**Leave-One-Experiment-Out**: train on three, "
                       "test on the fourth).")
        st.caption("Tabs: **Signal Explorer** · **Model Performance** · **Quality Prediction Demo**")
    with b2, st.container(border=True, key="ws_branch_image"):
        th.label("Branch 2 · Image defect detection")
        st.markdown("**Where are the defects on this weld bead?**")
        n_img = f"{imgs['images']:,} images · {imgs['boxes']:,} annotated defects · " if imgs else ""
        st.caption("Weld-bead photographs → YOLO11s detector → boxes for pores, deposits, discontinuities and "
                   f"stains. {n_img}public LoHi-WELD dataset.")
        if tm:
            with st.container(key="ws_hero_overview_img"):
                c = st.columns(2)
                c[0].metric("Test mAP@0.5", pct(tm["test"]["mAP50"]), border=True,
                            help="Held-out test split (455 images); AP was computed once after model selection.")
                c[1].metric("Test mAP@0.5:0.95", pct(tm["test"]["mAP50_95"]), border=True,
                            help="Stricter box-overlap criterion (IoU 0.5 to 0.95).")
            st.caption("Mean average precision on the held-out test split (grouped split: both crops of an "
                       "acquisition stay in the same split).")
        st.caption("Tab: **Image Defect Detection**")

    with st.container(border=True, key="ws_panel_reliability_layer"):
        st.markdown("**Supporting layer · Trust & Reliability** — for each branch separately: is the confidence "
                    "calibrated, which results should a person review first (Inspection Priority Score), and does an "
                    "input look unlike the training data? Tab: **Trust & Reliability**.")
    st.caption("The two branches use **different, unpaired datasets** (different welds) and are never combined: "
               "there is no fused signal + image prediction, and their metrics are not comparable with each other.")

    with st.container(border=True, key="ws_findings"):
        st.markdown("##### Key findings")
        sig, img = [], []
        if folds is not None:
            f = folds[(folds.feature_set == F46) & (folds.model == "Logistic Regression")].balanced_accuracy
            sig.append(f"Results depend strongly on the held-out experiment ({pct(f.min())} to {pct(f.max())}).")
        if ws is not None:
            m = ws[(ws.scope == "all experiments") & (ws.feature_set == F46) & (ws.model == "Logistic Regression")]
            sig.append("The models mostly separate **whole runs**; inside a run they barely distinguish bad from "
                       f"good segments (median difference {m.median_difference_pts.iloc[0]:.2f} points).")
        sig.append("A semi-supervised **self-training** experiment with unlabelled windows did **not** meaningfully "
                   "improve the supervised model.")
        if tm:
            op = tm.get("test_operating_point_conf025_from_confusion_matrix", {})
            per = tm["test"]["per_class"]
            best = max(per, key=lambda k: per[k]["AP50"])
            img.append(f"Best-detected class: **{best}** (test AP@0.5 {per[best]['AP50']:.1%}).")
            if "pore" in op:
                img.append(f"Small **pores** are often missed (recall {op['pore']['recall']:.0%} at confidence 0.25); "
                           "deposit and stain are sometimes confused.")
        f1, f2 = st.columns(2, gap="medium")
        f1.markdown("**Signal**\n" + "\n".join(f"- {s}" for s in sig))
        if img:
            f2.markdown("**Image**\n" + "\n".join(f"- {s}" for s in img))

    with st.expander("Dataset details"):
        th.label("Signal dataset")
        c = st.columns(4)
        c[0].metric("Recorded windows", f"{ov['total']:,}", border=True,
                    help=f"Each window = {ov['samples_per_window']} current + {ov['samples_per_window']} voltage samples")
        c[1].metric("Experiments", ov["experiments"], border=True)
        c[2].metric("Welding runs", ov["runs"], border=True,
                    help="Runs are identified by (experiment, run ID); run IDs repeat across experiments.")
        c[3].metric("Labelled windows", f"{ov['labelled']:,}", border=True,
                    help=f"Labelled bad or good. The other {ov['unlabelled']:,} windows ({ov['unlabelled'] / ov['total']:.1%}) are unlabelled (−1).")
        st.plotly_chart(ch.label_by_experiment(dd.per_experiment_labels(idx)), width="stretch")
        st.caption(f"Sampling rate {ov['sample_rate_hz'] / 1000:g} kHz · window length {ov['window_ms']:g} ms · "
                   "dataset DOI [10.5281/zenodo.15497262](https://doi.org/10.5281/zenodo.15497262)")
        if imgs:
            th.label("Image dataset")
            st.dataframe(imgs["table"], hide_index=True, width="stretch")
            st.caption(f"LoHi-WELD weld-bead images, {imgs['boxes']:,} annotated defect boxes in total. Not the "
                       "welds of the signal dataset.")

    with st.container(border=True, key="ws_notes_overview"):
        st.markdown("**Limitations.** Research prototype, not validated for industrial use. Signal branch: trained "
                    "and tested on four experiments from one dataset; predictions are made offline on recorded data "
                    "(nothing is connected to a welding machine), and unlabelled windows cannot be checked. Image "
                    "branch: one public dataset; performance on other cameras or welding processes is unknown.")


# =========================================================================== 2. Signal Explorer
def section_signals():
    th.eyebrow(SIGNAL_BRANCH)
    st.subheader("Signal Explorer")
    idx = guarded(load_index, what="signals")
    if idx is None:
        return
    fs = dd.parquet_sample_rate()
    st.caption("Browse the raw current and voltage of any recorded window, see where it sits in its welding run "
               "and inspect the 46 features extracted from it.")
    with st.container(border=True, key="ws_controls_sig"):
        run_df, pos = window_picker(idx, "sig")
        n = 1
        if pos is not None:
            n = st.segmented_control("Consecutive windows", [1, 5, 10], default=1, key="sig_n",
                                     format_func=lambda v: f"{v} × 2 ms = {v * 2} ms") or 1
    if pos is None:
        return
    sel = run_df[(run_df.pos_in_run >= pos) & (run_df.pos_in_run < pos + n)]
    offsets = guarded(load_offsets, what="raw waveforms (raw CSV needed at data/raw/welding_data.csv)")
    if offsets is None:
        return
    wins = guarded(rw.read_windows, sel.row.tolist(), offsets,
                   sel[["label", "exp_id", "welding_run_id"]].to_dict("records"), what="the selected window(s)")
    if not wins:
        return
    first = wins[0]
    labs = [dd.LABEL_NAMES[w.label] for w in wins]
    st.markdown(f"Experiment **{first.exp_id}** · run **{first.welding_run_id}** · window **{pos + 1:,}** of "
                f"{len(run_df):,} · recorded label **{labs[0]}** · "
                f"{len(wins) * rw.N_SAMPLES / fs * 1000:g} ms shown")
    cur = np.concatenate([w.current for w in wins])
    vol = np.concatenate([w.voltage for w in wins])
    st.plotly_chart(ch.waveform(cur, vol, fs, first.row, len(wins), labs,
                                f"Current and voltage — experiment {first.exp_id}, run {first.welding_run_id}"),
                    width="stretch")
    st.plotly_chart(ch.run_timeline(run_df, pos, len(wins), title=f"Labels along run {first.welding_run_id}"),
                    width="stretch")
    st.caption(ch.TIMELINE_NOTE)
    with st.expander("Features of the first selected window (46) and data source"):
        comb = guarded(load_combined, what="feature values")
        if comb is not None:
            v = comb.iloc[first.row][fm.FEATURES]
            st.dataframe(pd.DataFrame({"feature": v.index, "value": v.to_numpy(float)}).style.format({"value": "{:.6g}"}),
                         hide_index=True, width="stretch", height=320)
        st.caption(f"Raw samples read from the recorded CSV ({rw.N_SAMPLES} per channel at {fs / 1000:g} kHz = "
                   f"{rw.N_SAMPLES / fs * 1000:g} ms per window); consecutive windows of a run are continuous. "
                   f"CSV data row {first.row:,}, read-only and checked against the processed metadata.")


# =========================================================================== 3. Model Performance
def section_performance():
    th.eyebrow(SIGNAL_BRANCH)
    st.subheader("Signal model performance")
    agg = guarded(load, "supervised_aggregate", what="model performance")
    folds = guarded(load, "supervised_folds", what="per-experiment performance")
    if agg is None or folds is None:
        return
    st.markdown("How well the signal models predict weld quality on experiments they never saw "
                "(**Leave-One-Experiment-Out**: train on three experiments, test on the fourth; labelled windows only, "
                "no tuning on test data).")

    # ---- window level
    with st.container(border=True, key="ws_panel_window"):
        st.markdown("#### Window-level results · 2 ms windows")
        a = agg.set_index(["features", "model"])
        short = {"Logistic Regression": "LR", "Random Forest": "RF"}
        with st.container(key="ws_hero_perf"):
            c = st.columns(4)
            for col, (feat, model) in zip(c, [("46 features", "Logistic Regression"), ("46 features", "Random Forest"),
                                              ("14 features", "Logistic Regression"), ("14 features", "Random Forest")]):
                r = a.loc[(feat, model)]
                col.metric(f"{short[model]} · {feat}", pct(r.pooled_balanced_accuracy), border=True,
                           help=f"{model}: pooled balanced accuracy. F1 (bad class) {pct(r.pooled_f1)}.")
        st.caption("Pooled balanced accuracy · LR = Logistic Regression · RF = Random Forest.")
        f46 = folds[folds.feature_set == F46]
        st.plotly_chart(ch.per_experiment_bars(f46, "model", dd.MODELS, "balanced_accuracy",
                                               "Balanced accuracy per held-out experiment — 46 features",
                                               "window (2 ms)"), width="stretch")
        with st.expander("All pooled metrics, confusion matrices and 14 vs 46 features"):
            cols = ["model", "features", "pooled_accuracy", "pooled_precision", "pooled_recall", "pooled_f1",
                    "pooled_balanced_accuracy"]
            t = agg[cols].rename(columns=lambda s: s.replace("pooled_", "").replace("_", " "))
            st.dataframe(t.style.format(pct_style(t, t.columns[2:])), hide_index=True, width="stretch")
            st.caption("Precision, recall and F1 refer to the bad class.")
            cc = st.columns(2, gap="large")
            for col, m in zip(cc, dd.MODELS):
                col.plotly_chart(ch.confusion_heatmap(dd.confusion(f46[f46.model == m]), f"{m} — 46 features, pooled"),
                                 width="stretch")
            lr = folds[folds.model == "Logistic Regression"]
            st.plotly_chart(ch.per_experiment_bars(lr, "features", ["14 features", "46 features"], "balanced_accuracy",
                                                   "Logistic Regression: 14 vs 46 features", "window (2 ms)",
                                                   colors=[ch.EMPHASIS_MUTED, ch.SERIES[0]]), width="stretch")

    # ---- block level
    with st.container(border=True, key="ws_panel_block"):
        st.markdown("#### 20 ms block-level results · separate evaluation unit")
        st.caption("A block = 10 consecutive windows of one run; only blocks whose 10 labels agree are scored. "
                   "These numbers are **not comparable** with the window-level results above.")
        ba = guarded(load, "block_aggregate", what="block-level metrics")
        if ba is not None:
            t = ba[["approach_name", "model", "pooled_balanced_accuracy", "pooled_f1", "pooled_precision",
                    "pooled_recall"]].rename(columns={"approach_name": "approach", "pooled_balanced_accuracy":
                                                      "balanced accuracy", "pooled_f1": "F1 (bad)",
                                                      "pooled_precision": "precision (bad)",
                                                      "pooled_recall": "recall (bad)"})
            st.dataframe(t.style.format(pct_style(t, t.columns[2:])), hide_index=True, width="stretch")
            st.caption(f"Pooled over {int(ba.n_oof_predictions.iloc[0]):,} pure blocks of the held-out experiments.")

    # ---- self-training (supplementary experiment)
    cmp = guarded(load, "ss_compare", what="the semi-supervised comparison")
    if cmp is not None:
        with st.container(border=True, key="ws_panel_selftrain"):
            th.label("Supplementary experiment")
            st.markdown("#### Semi-supervised self-training · 2 ms windows")
            lo, hi = cmp.pooled_balanced_accuracy_delta.min(), cmp.pooled_balanced_accuracy_delta.max()
            st.markdown(f"Adding pseudo-labelled unlabelled windows (threshold 0.90) changed pooled balanced accuracy by "
                        f"**{lo * 100:+.2f} to {hi * 100:+.2f} percentage points**: **no meaningful improvement** over "
                        "supervised Logistic Regression.")
            d = cmp.assign(fraction=cmp.fraction_pct.astype(str) + "%")
            st.plotly_chart(ch.paired_dots(d, "fraction", "pooled_balanced_accuracy_sup",
                                           "pooled_balanced_accuracy_self", "Supervised", "Self-training",
                                           "Pooled balanced accuracy by labelled fraction", "Balanced accuracy",
                                           "window (2 ms), pooled; y-axis zoomed"), width="stretch")
            sup = cmp.set_index("fraction_pct").pooled_balanced_accuracy_sup
            st.caption(f"Supervised LR scored {pct(sup[10])} with 10% of labels and {pct(sup[100])} with 100%. This is "
                       "an observation from one seed and four folds, not proof that 10% of labels is enough.")
            with st.expander("Per-experiment changes and pseudo-labels"):
                deltas = guarded(load, "ss_fold_deltas", what="per-experiment changes")
                if deltas is not None:
                    pooled = cmp.set_index(cmp.fraction_pct.astype(str) + "%").pooled_balanced_accuracy_delta
                    st.plotly_chart(ch.delta_heatmap(deltas, pooled, "delta_balanced_accuracy",
                                                     "Self-training minus supervised — balanced accuracy",
                                                     "percentage points; blue = self-training higher"),
                                    width="stretch")
                pseudo = guarded(load, "ss_pseudo", what="pseudo-label counts")
                if pseudo is not None:
                    st.plotly_chart(ch.pseudo_label_bars(pseudo), width="stretch")
                    st.caption("Pseudo-labels are the model's own predictions on unlabelled windows; their accuracy "
                               "cannot be checked.")

    # ---- run level
    with st.expander("Run-level and within-run analysis"):
        st.markdown("On the 58 runs that contain both bad and good segments, we compare the predicted-bad share on "
                    "a run's bad segments with that on its good segments. Values near 0 mean the model gives both "
                    "the same prediction, i.e. it recognises the run rather than the weld quality.")
        wr = guarded(load, "within_runs", what="within-run differences")
        if wr is not None:
            wr = wr.assign(arm=wr.model.str.replace("Logistic Regression", "LR").str.replace("Random Forest", "RF")
                           + " · " + wr.features)
            order = ["LR · 14 features", "LR · 46 features", "RF · 14 features", "RF · 46 features"]
            st.plotly_chart(ch.within_run_strip(wr, "arm", order, "Within-run difference per mixed run",
                                                "percentage points; light tick = median"), width="stretch")
        rs = guarded(load, "run_summary", what="per-run summary")
        if rs is not None:
            st.plotly_chart(ch.run_fraction_scatter(rs, "Logistic Regression"), width="stretch")
        st.caption("Sources: results/real_data_advanced_features/, real_data_semi_supervised/, real_data_multiwindow/, "
                   "real_data_run_level/.")


# =========================================================================== 4. Quality Prediction Demo
def section_prediction():
    th.eyebrow(SIGNAL_BRANCH + " · offline demo")
    st.subheader("Interactive prediction on recorded welding data")
    st.caption("Pick a recorded 2 ms window; the saved 46-feature Logistic Regression predicts Good or Bad. "
               "Recorded data only — no welding machine is connected.")
    art = guarded(load_model, what="the saved demo model")
    idx = guarded(load_index, what="window metadata")
    comb = guarded(load_combined, what="processed features")
    if art is None or idx is None or comb is None:
        if art is None:
            st.code("python -m src.final_model", language="bash")
        return
    with st.container(border=True, key="ws_controls_pred"):
        run_df, pos = window_picker(idx, "pred")
    if pos is None:
        return
    meta = run_df[run_df.pos_in_run == pos].iloc[0]
    row, actual = int(meta.row), int(meta.label)
    saved = comb.iloc[row]
    if (int(saved.exp_id), int(saved.welding_run_id), int(saved.label)) != \
            (int(meta.exp_id), int(meta.welding_run_id), actual):
        st.error("Processed features are not aligned with the selected window; nothing is predicted.")
        return

    # features from the raw recorded samples (same extraction code as the evaluation pipeline)
    window, source = None, "processed"
    try:
        offsets = load_offsets()
        window = rw.read_window(row, offsets, {k: meta[k] for k in ("label", "exp_id", "welding_run_id")})
        feats = fm.features_for_window(window.current, window.voltage)
        source = "raw"
    except rw.RawDataError as exc:
        st.warning(f"Raw CSV unavailable ({exc}); using the saved processed features of this window, which were "
                   "computed by the same extraction code.", icon="📁")
        feats = saved[fm.FEATURES].to_frame().T.astype(float)
    cons = fm.feature_consistency(feats, saved)
    if not cons["match"]:
        st.error(f"Features computed from the raw window differ from the processed dataset "
                 f"({', '.join(cons['mismatched'][:5])}); the prediction is withheld.")
        return
    p = fm.predict(art, feats).iloc[0]
    status = fm.verification_status(actual, int(p.predicted_label))

    held = guarded(load_heldout46, what="the held-out check")
    h = None
    if held is not None:
        h = held.iloc[row]
        if (int(h.exp_id), int(h.welding_run_id), int(h.label), int(h.test_experiment)) != \
                (int(meta.exp_id), int(meta.welding_run_id), actual, int(meta.exp_id)):
            st.error("Saved held-out prediction does not match this window; it is not shown.")
            h = None

    th.label("Result for the selected window")
    with st.container(key="ws_hero_pred"):
        c = st.columns(4)
        c[0].metric("Model prediction", p.predicted_name, border=True,
                    help=f"Demo model trained on all labelled windows. P(Good) = {p.p_good:.1%}.")
        c[1].metric("P(Bad)", f"{p.p_bad:.1%}", border=True, help="Decision threshold 50 %.")
        c[2].metric("Recorded label", dd.LABEL_NAMES[actual], border=True,
                    help="Label stored in the dataset (−1 = unlabelled). Shown separately from the prediction.")
        if h is not None:
            c[3].metric("Held-out check", dd.LABEL_NAMES[int(h.y_pred)], border=True,
                        help="Saved prediction of the leave-one-experiment-out model for this window's experiment "
                             "(same 46-feature pipeline). This model never saw this experiment.")
    if status == "unverifiable":
        st.info("**Unlabelled window (label −1).** There is no recorded label, so this prediction cannot be verified.",
                icon="❔")
    else:
        msg = "agrees with" if status == "agrees" else "disagrees with"
        (st.success if status == "agrees" else st.warning)(f"The prediction **{msg}** the recorded label.")
        st.caption("The demo model was trained on all labelled windows, including this one, so agreement here is "
                   "not evidence of accuracy. The honest estimate is the held-out result (Model Performance).")
    if h is not None:
        hl = guarded(load, "headline_results", what="headline results")
        ref = f" {pct(hl['lr46'])}" if hl is not None else ""
        st.caption(f"Held-out check = model trained **without experiment {int(meta.exp_id)}** "
                   f"(P(Bad) = {h.p_bad:.1%}); predictions like this are behind the reported{ref} balanced accuracy.")

    _signal_trust_panel(row)
    if window is not None:
        st.plotly_chart(ch.waveform(window.current, window.voltage, dd.parquet_sample_rate(), row, 1,
                                    [dd.LABEL_NAMES[actual]], "Input window — recorded current and voltage"),
                        width="stretch")
    with st.expander("P(Bad) along the whole run"):
        lines = {"Demo model (all labels)": fm.predict(art, comb.iloc[run_df.row.to_numpy()]).p_bad.to_numpy()}
        if held is not None and h is not None:
            lines["Held-out model (LOEO)"] = held.p_bad.to_numpy()[run_df.row.to_numpy()]
        st.plotly_chart(ch.run_timeline(run_df, pos, 1, lines, f"P(Bad) along run {int(meta.welding_run_id)} "
                                        f"(experiment {int(meta.exp_id)})"), width="stretch")
        st.caption(ch.TIMELINE_NOTE + " Grey horizontal line = 0.5 decision threshold.")
    with st.expander("Model input: the 46 features of this window"):
        t = pd.DataFrame({"feature": fm.FEATURES, "computed": feats.iloc[0].to_numpy(float),
                          "saved in dataset": saved[fm.FEATURES].to_numpy(float)})
        st.dataframe(t.style.format({"computed": "{:.6g}", "saved in dataset": "{:.6g}"}), hide_index=True,
                     width="stretch", height=320)
        st.caption(f"Computed from the {'raw CSV samples' if source == 'raw' else 'saved processed features'}; "
                   f"maximum difference from the processed dataset: {cons['max_abs_diff']:.1e}. "
                   f"CSV data row {row:,}.")


# =========================================================================== 5. Image Defect Detection
def _image_metrics_panel(tm: dict) -> None:
    """Held-out test metrics of the detector, read from test_metrics.json (display only)."""
    t = tm["test"]
    with st.expander("Detector performance on the held-out test split (455 images)"):
        with st.container(key="ws_hero_img"):
            c1, c2 = st.columns(2, gap="medium")
            c1.metric("Test mAP@0.5", pct(t["mAP50"]), border=True,
                      help="Held-out test split (455 images), evaluated once after model selection on validation.")
            c2.metric("Test mAP@0.5:0.95", pct(t["mAP50_95"]), border=True,
                      help="Stricter box-overlap criterion (IoU 0.5 to 0.95).")
        pc = pd.DataFrame([{"defect": k, "precision": v["precision"], "recall": v["recall"], "AP@0.5": v["AP50"],
                            "AP@0.5:0.95": v["AP50_95"]} for k, v in t["per_class"].items()])
        st.dataframe(pc.style.format(pct_style(pc, pc.columns[1:])), hide_index=True, width="stretch")
        st.caption("AP was computed once after model selection. Precision and recall as reported by the Ultralytics test "
                   "evaluation; AP summarises all confidence thresholds (final_test_evaluation/test_metrics.json).")


def section_image_detection():
    import hashlib

    th.eyebrow(IMAGE_BRANCH)
    st.subheader("Weld-bead image defect detection")
    st.caption("Detect pores, deposits, discontinuities and stains with YOLO11s (public LoHi-WELD images — not the "
               "welds of the signal dataset).")
    try:
        from src.image_detection import inference as inf
        from src.image_detection.config import PROCESSED_ROOT
    except ImportError as exc:                                     # pragma: no cover
        st.warning(f"Image branch not available: {exc}", icon="📁")
        return
    tm = load_image_test_metrics()
    try:
        load_detector()
    except inf.DetectorUnavailable as exc:
        if tm:
            _image_metrics_panel(tm)
        st.warning(f"Detector unavailable: {exc}", icon="📁")
        return

    with st.container(border=True, key="ws_controls_img"):
        c1, c3 = st.columns([1.6, 1], gap="medium")
        source = c1.segmented_control("Image source", ["Example from test set", "Upload an image"],
                                      default="Example from test set", key="img_source") or "Example from test set"
        show_gt = False
        if source == "Example from test set":
            show_gt = c3.toggle("Show ground truth (white)", value=False, key="img_show_gt",
                                help="Overlay the annotated defect boxes of this test image in white.")
        c2, c3 = st.columns([1.6, 1], gap="medium")
        up = stem = None
        if source == "Upload an image":
            up = c2.file_uploader("Weld image (JPG, PNG or BMP)", type=["jpg", "jpeg", "png", "bmp"],
                                  key="img_upload")
        else:
            ex = load_test_examples()
            names = {r.stem: f"{r.stem} · {r.resolution} resolution · {r.n_boxes} annotated defects"
                     for r in ex.itertuples()}
            stem = c2.selectbox("Test image", list(names), format_func=names.get, key="img_example")
        conf = c3.slider("Confidence threshold", 0.05, 0.95, inf.DEFAULT_CONF, 0.05, key="img_conf",
                         help="Show detections at or above this confidence. 0.25 is the threshold used in the "
                              "reported test confusion matrix.")

    with st.container():
        gt = None
        if source == "Upload an image":
            if up is None:
                st.info("Upload a weld-bead image to run the detector. The file is processed in memory and not saved.")
                if tm:
                    _image_metrics_panel(tm)
                return
            data = up.getvalue()
            name = up.name
        else:
            path = PROCESSED_ROOT / "images" / "test" / f"{stem}.jpg"
            data = path.read_bytes()
            name = path.name
        try:
            image = inf.read_image(data)
        except inf.InvalidImage as exc:
            st.error(str(exc))
            return
        key = hashlib.sha256(data).hexdigest()
        with st.spinner("Running the detector..."):
            all_dets, emb = run_detection(key, data)
            dets = inf.filter_conf(all_dets, conf)
        rel, rel_error = load_image_reliability()
        if source == "Example from test set":
            gt = inf.ground_truth(PROCESSED_ROOT / "labels" / "test" / f"{stem}.txt", image.width, image.height)

        counts = inf.class_counts(dets)
        with st.container(key="ws_counts_img"):
            c = st.columns([1, 0.85, 0.95, 1.25, 0.85])
            c[0].metric("Detections", len(dets), border=True)
            for col, cls in zip(c[1:], counts):
                with col, st.container(key=f"ws_cls_{cls}"):
                    st.metric(cls.capitalize(), counts[cls], border=True)
        legend = th.swatch_legend({k: th.CLASS_HEX[k] for k in counts})
        if show_gt:
            legend += " &nbsp; " + th.swatch_legend({"annotated ground truth": "#ffffff"})
        st.markdown(f"<p style='font-size:0.85rem;color:#a9b6c9;margin:0.1rem 0 0.4rem 0'>{legend}</p>",
                    unsafe_allow_html=True)
        gt_txt = "" if gt is None else (f" · white = {len(gt)} annotated defects" if show_gt
                                        else f" · {len(gt)} annotated defects in this test image")
        # Display copy rendered at its final size (≤ 1460 px, so st.image does not resample it) and sent as PNG
        # (no JPEG artefacts on box edges / labels). Tall images get a narrower copy so they fit on screen.
        disp_w = min(inf.DISPLAY_WIDTH, max(480, round(1000 * image.width / image.height)))
        shown_gt = gt if show_gt else None
        # wide strips scroll sideways on phones instead of shrinking to an unreadable height (theme.py)
        with st.container(key="ws_imgview_wide" if image.width >= 2 * image.height else "ws_imgview"):
            st.image(inf.to_png(inf.render(image, dets, shown_gt, disp_w)), output_format="PNG", width="content")
        st.caption(f"{name} · original {image.width} × {image.height} px · detections at confidence "
                   f"≥ {conf:.2f}{gt_txt}")
        full_w = max(image.width, disp_w)
        d1, d2 = st.columns([1, 2.2], gap="small", vertical_alignment="center")
        d1.download_button("Download annotated PNG", data=lambda: inf.to_png(inf.render(image, dets, shown_gt, full_w)),
                           file_name=f"{name.rsplit('.', 1)[0]}_detections.png", mime="image/png",
                           on_click="ignore", icon=":material/download:", key="dl_img_annotated",       # not "img_": buttons cannot be re-saved in session state
                           help=f"Annotated image at {full_w} px width (created in memory, nothing is saved).")
        d2.caption("Use the expand icon on the image for a full-screen view.")
        with st.expander("Original image (no boxes)"):
            # same enlargement as the annotated image, so the two line up
            st.image(inf.to_png(inf.render(image, dets.iloc[0:0], None, disp_w)), output_format="PNG",
                     width="content")
        _image_trust_panel(rel, rel_error, all_dets, emb)
        if len(dets):
            t = dets[["class_name", "confidence", "x1", "y1", "x2", "y2"]]
            fmt = {"confidence": "{:.3f}", "x1 (px)": "{:.0f}", "y1 (px)": "{:.0f}", "x2 (px)": "{:.0f}", "y2 (px)": "{:.0f}"}
            if rel is not None:                       # every shown detection is a candidate (slider >= 0.05)
                cal = rel.calibrate(dets)
                t = t.assign(**{"calibrated confidence": cal.calibrated_confidence.to_numpy(),
                                "borderline": np.where(cal.borderline.to_numpy(), "yes", "")})
                fmt["calibrated confidence"] = "{:.3f}"
            t = t.rename(columns={"class_name": "defect", "confidence": "raw confidence", "x1": "x1 (px)",
                                  "y1": "y1 (px)", "x2": "x2 (px)", "y2": "y2 (px)"})
            fmt["raw confidence"] = fmt.pop("confidence")
            first = [c_ for c_ in ("defect", "raw confidence", "calibrated confidence", "borderline") if c_ in t.columns]
            t = t[first + [c_ for c_ in t.columns if c_ not in first]]          # confidences before coordinates
            st.dataframe(t.style.format(fmt), hide_index=True, width="stretch")
            if rel is not None:
                st.caption("Raw confidence = detector score (the slider filters on it). Calibrated confidence = "
                           "estimated probability that the box is correct (right class, IoU ≥ 0.5); it says nothing "
                           "about missed defects.")
        else:
            st.info(f"No defects detected at confidence ≥ {conf:.2f}.")
        if tm:
            _image_metrics_panel(tm)
        op = (tm or {}).get("test_operating_point_conf025_from_confusion_matrix", {}).get("pore")
        pore_txt = f" (pore recall {op['recall']:.0%} at confidence 0.25)" if op else ""
        with st.container(border=True, key="ws_notes_image"):
            st.caption("Detections are model outputs on a single image, not a certified inspection. On the test set "
                       f"the detector misses many small pores{pore_txt} and confuses deposit with stain. Performance "
                       "on images from other cameras or welding processes is unknown.")


# =========================================================================== reliability panels
def _image_trust_panel(rel, rel_error, all_dets, emb) -> None:
    """Image-level reliability assessment (independent of the display slider)."""
    with st.container(border=True, key="ws_panel_img_trust"):
        if rel is None:
            st.markdown("**Trust assessment**")
            st.info(f"Reliability assessment unavailable: {rel_error}", icon="❔")
            return
        a = rel.assess(all_dets, emb)
        pol = rel.policy
        st.markdown(f"**Trust assessment** &nbsp;{th.state_badge(a['state'])}", unsafe_allow_html=True)
        st.caption(f"{a['explanation']} Priority score {a['ips']:.0f}/100 · "
                   f"{a['n_borderline']} borderline detection(s).")
        details = st.expander("Reliability indicators")
    with details:
        c = st.columns(4)
        c[0].metric("Inspection Priority Score", f"{a['ips']:.0f} / 100", border=True,
                    help=f"Orders results for human attention: 100 × ({pol.w_u:g} × min(1, uncertainty / τu) + "
                         f"{pol.w_d:g} × min(1, novelty / τd)). Review threshold {pol.tau_r:.1f}. Not a weld-severity score.")
        c[1].metric("Ambiguity mass", f"{a['ambiguity_mass']:.2f}", border=True,
                    help=f"Sum of 4q(1−q) over candidate detections (confidence ≥ 0.05; q = "
                         f"{'calibrated' if rel.uncertainty_source == 'calibrated' else 'raw'} confidence). "
                         f"'Uncertain result' at ≥ {pol.tau_u:.2f} (90th percentile on validation).")
        c[2].metric("Novelty distance", f"{a['novelty_distance']:.1f}", border=True,
                    help=f"Mahalanobis distance of the image embedding to the training images. 'Unfamiliar input' at "
                         f"≥ {pol.tau_d:.1f} (99th percentile on validation, ~1 % of comparable images).")
        c[3].metric("Borderline detections", f"{a['n_borderline']} of {a['n_candidates']}", border=True,
                    help="Candidate detections whose calibrated confidence lies between 0.25 and 0.75.")
        st.caption("Fitted on the validation split. These describe the model's own reliability for this image; they "
                   "do not guarantee that the weld or the detections are correct and cannot reveal missed defects.")


def _signal_trust_panel(row: int) -> None:
    """Held-out reliability view of one window (as if its experiment were new)."""
    wr = guarded(load_window_reliability, what="the reliability layer")
    if wr is None:
        return
    r = wr.iloc[row]
    if int(r.row) != row or not isinstance(r.state, str) or not r.state:
        st.info("Reliability assessment unavailable for this window.", icon="❔")
        return
    with st.container(border=True, key="ws_panel_sig_trust"):
        st.markdown(f"**Trust assessment** &nbsp;{th.state_badge(r.state)}", unsafe_allow_html=True)
        st.caption(f"{rp.STATE_HELP[r.state]} Held-out view: experiment {int(r.test_experiment)} treated as new; "
                   "says how far to trust the automated result, not whether the weld is good.")
        details = st.expander("Reliability indicators (held-out view)")
    with details:
        c = st.columns(3)
        c[0].metric("Inspection Priority Score (held-out)", f"{r.ips:.0f} / 100", border=True,
                    help="Computed from the leave-one-experiment-out prediction with thresholds fitted only on the "
                         "other three experiments. Not a weld-severity score.")
        c[1].metric("Decision confidence (held-out)", f"{r.confidence:.1%}", border=True,
                    help="Confidence of the held-out model in its decision (raw or calibrated, as chosen on the "
                         "training experiments of this fold). A calibrated value below 50 % means the calibration "
                         "map disagrees with the decision; the decision itself is never changed.")
        c[2].metric("Novelty (× threshold)", f"{r.novelty_v:.2f}", border=True,
                    help="Mahalanobis distance of the 46 features to the training experiments, divided by the "
                         "'unfamiliar' threshold (≥ 1 = unfamiliar input).")
        st.caption("These belong to the held-out (LOEO) model, not to the demo model above.")


def _open_in_image_tab(stem: str) -> None:
    st.session_state["nav"] = "Image Defect Detection"
    st.session_state["img_source"] = "Example from test set"
    st.session_state["img_example"] = stem


def _trust_image() -> None:
    try:
        summ = load_rel("image", "summary")
        cal = load_rel("image", "calibration_metrics.csv")
        sel = rd.with_expected_random(load_rel("image", "selective_metrics.csv"))
        pol = load_rel("image", "policy_results.csv")
        bins = load_rel("image", "reliability_bins.csv")
        curves = load_rel("image", "risk_coverage_curves.csv")
        hist = load_rel("image", "confidence_distribution.csv")
        prox = load_rel("image", "novelty_proxy_results.csv")
        scores = load_rel("image", "image_scores_test.csv")
    except (dd.DashboardDataError, OSError) as exc:
        st.warning(f"Image reliability results unavailable: {exc}", icon="📁")
        return
    best = summ["calibration_selected"]
    ct = cal[(cal.split == "test") & (cal.scope == "all candidates (conf >= 0.05)")].set_index("method")
    p_all = pol[(pol.split == "test") & (pol.scope == "all")].iloc[0]
    clean = prox[prox.variant == "clean test"].iloc[0]
    th.label("Image branch · held-out test split (fitted on validation only)")
    with st.container(key="ws_hero_trust_img"):
        c = st.columns(4)
        c[0].metric("Detection ECE: raw → calibrated", f"{ct.loc['identity', 'd_ece']:.3f} → {ct.loc[best, 'd_ece']:.3f}",
                    border=True, help=f"Expected calibration error of candidate detections (confidence ≥ 0.05) on test. "
                                      f"Calibration method chosen on validation: {best}.")
        c[1].metric("Automated coverage (test)", pct(p_all.coverage), border=True,
                    help=f"Share of test images in the state 'Automated result — review not currently flagged'. "
                         f"Validation target {summ['policy']['target_coverage']:.0%}.")
        c[2].metric("Detection error: all → automated", f"{p_all.risk_all:.1%} → {p_all.risk_accepted:.1%}", border=True,
                    help="Pooled (FP + FN) / (TP + FP + FN) at the reported operating point (confidence ≥ 0.25, IoU ≥ 0.5).")
        c[3].metric("Unfamiliar flags, clean test", pct(clean.flag_rate_mahalanobis), border=True,
                    help="Design rate ≈ 1 % (99th percentile of validation novelty).")
    rr = summ["bootstrap"]["risk_reduction_automated_vs_all"]
    st_ = sel[sel.split == "test"].set_index("score")
    corr = prox[~prox.variant.isin(["clean test", "validation (threshold data)"])].flag_rate_mahalanobis
    _findings([
        f"**Lower calibration error on this test split** ({CAL_NAMES.get(best, best)}, fitted on validation). It concerns "
        "only the probability of a match at IoU 0.5, not localisation or missed defects.",
        f"**The review policy gives a moderate benefit:** accepted images have a lower error, but it remains high "
        f"({p_all.risk_accepted:.0%}; 95 % CI of the reduction {rr['ci95'][0] * 100:+.1f} to {rr['ci95'][1] * 100:+.1f} pp, grouped bootstrap).",
        f"**Prioritisation:** the Inspection Priority Score ranks errors better than a random order (AURC "
        f"{st_.loc['inspection priority score', 'aurc']:.3f} vs an expected {st_.loc['random order', 'risk_full_coverage']:.3f}), "
        "but it is not shown to outrank novelty alone or the most ambiguous detection.",
        f"**Novelty (proxy):** synthetically corrupted images are flagged {corr.min():.0%}–{corr.max():.0%} of the time."])

    with st.expander("1 · Confidence and calibration (detection level)"):
        st.caption("What is calibrated: P(candidate detection is correct | raw confidence, class). A detection is "
                   "correct if it matches an annotated defect of the same class with IoU ≥ 0.5. Misses are not covered.")
        c1, c2 = st.columns(2, gap="large")
        tb = bins[bins.split == "test"]
        c1.plotly_chart(ch.reliability_diagram({k: g for k, g in tb.groupby("method", sort=False)},
                                               "Reliability diagram — test candidates", "candidate detection"),
                        width="stretch")
        c2.plotly_chart(ch.confidence_hist(hist[hist.split == "test"], "calibrated",
                                           "Calibrated confidence: correct vs incorrect (test)", "candidate detection"),
                        width="stretch")
        cls = cal[(cal.split == "test") & cal.scope.str.startswith("class:")]
        tbl = cls[cls.method == "identity"].set_index("scope")[["n", "precision", "d_ece", "auroc_correct_vs_incorrect"]] \
            .join(cls[cls.method == best].set_index("scope")[["d_ece"]], rsuffix="_cal")
        tbl = tbl.reset_index().rename(columns={"scope": "class", "n": "candidates", "precision": "share correct",
                                                "d_ece": "ECE raw", "d_ece_cal": f"ECE calibrated ({best})",
                                                "auroc_correct_vs_incorrect": "AUROC raw conf (correct vs not)"})
        tbl["class"] = tbl["class"].str.replace("class: ", "", regex=False)
        st.dataframe(tbl.style.format({"share correct": "{:.1%}", "ECE raw": "{:.3f}", f"ECE calibrated ({best})": "{:.3f}",
                                       "AUROC raw conf (correct vs not)": "{:.3f}", "candidates": "{:,}"}),
                     hide_index=True, width="stretch")

    with st.expander("2 · Selective prediction and review policy (image level)"):
        st.caption(f"Uncertainty source chosen on validation: {summ['uncertainty_source']} confidence; IPS weights "
                   f"{summ['policy']['w_u']:g} / {summ['policy']['w_d']:g}. Images are accepted in order of a review score (most trusted first). Risk = pooled (FP + FN) / "
                   "(TP + FP + FN) of the accepted images at the operating point.")
        order = ["ambiguity mass (calibrated)" if summ["uncertainty_source"] == "calibrated" else "ambiguity mass (raw confidence)",
                 "detection count (>= 0.25)", "inspection priority score"]
        c1, c2 = st.columns([3, 2], gap="large")
        c1.plotly_chart(ch.coverage_risk(curves[curves.split == "test"], order, "Coverage vs risk — test images",
                                         "image", risk_label="Detection error among accepted"), width="stretch")
        s = sel[sel.split == "test"][["score", "aurc", "risk_at_0.7"]]
        c2.dataframe(s.rename(columns={"aurc": "AURC", "risk_at_0.7": "risk @70%"}).style.format(
            {"AURC": "{:.3f}", "risk @70%": "{:.3f}"}), hide_index=True, width="stretch")
        c2.caption(f"Risk at 100 % coverage: {sel[sel.split == 'test'].risk_full_coverage.iloc[0]:.3f}. Lower AURC = "
                   "errors concentrated in the images sent to review. Detection count is a deliberately simple "
                   "baseline.")
        ps = pol[pol.split == "test"]
        st.dataframe(ps[["scope", "coverage", "risk_all", "risk_accepted", "risk_flagged"]].rename(columns={
            "coverage": "automated share", "risk_all": "error, all", "risk_accepted": "error, automated",
            "risk_flagged": "error, flagged"}).style.format({c_: "{:.1%}" for c_ in ["automated share", "error, all",
                                                                                  "error, automated", "error, flagged"]}),
                     hide_index=True, width="stretch")

    with st.expander("3 · Novelty detection (proxy experiment)"):
        st.markdown(th.chip("Proxy: synthetic corruptions, not real welding distribution shift", "warn"),
                    unsafe_allow_html=True)
        pv = prox[~prox.variant.str.startswith("validation")]
        st.plotly_chart(ch.flag_rate_bars(pv, "variant", "flag_rate_mahalanobis",
                                          "Share flagged 'Unfamiliar input' (Mahalanobis)", "test image", ref=0.01),
                        width="stretch")
        c2 = st.container()
        c2.dataframe(pv[["variant", "auroc_vs_clean_mahalanobis", "auroc_vs_clean_knn", "detection_risk"]].rename(columns={
            "auroc_vs_clean_mahalanobis": "AUROC vs clean (Mahal.)", "auroc_vs_clean_knn": "AUROC vs clean (kNN)",
            "detection_risk": "detection error"}).style.format({"AUROC vs clean (Mahal.)": "{:.3f}",
                                                               "AUROC vs clean (kNN)": "{:.3f}", "detection error": "{:.1%}"}),
            hide_index=True, width="stretch")
        c2.caption("The corruptions test whether the score reacts to visibly degraded inputs. No real out-of-"
                   "distribution weld images were available, so detection of real unfamiliar welds is not shown.")

    with st.expander("4 · Review queue — test images ranked by Inspection Priority Score"):
        q = scores.sort_values("ips", ascending=False)
        states = ["All"] + [s_ for s_ in rp.STATES if s_ in set(q.state)]
        f = st.selectbox("Show state", states, key="rel_queue_state")
        if f != "All":
            q = q[q.state == f]
        show = q[["stem", "resolution", "state", "ips", "uncertainty", "novelty_distance", "n_operating", "errors", "n_gt"]]
        st.dataframe(show.rename(columns={"ips": "IPS", "uncertainty": "ambiguity", "novelty_distance": "novelty",
                                          "n_operating": "detections (≥0.25)", "errors": "FP+FN (eval only)",
                                          "n_gt": "annotated (eval only)"}).style.format(
            {"IPS": "{:.0f}", "ambiguity": "{:.2f}", "novelty": "{:.1f}"}), hide_index=True, width="stretch", height=320)
        st.caption("Columns marked 'eval only' use annotations and are shown to judge the queue; they are not available "
                   "for new images.")
        if len(q):
            pick = st.selectbox("Inspect an image from the queue", q.stem.tolist()[:200], key="rel_queue_pick")
            st.button("Open in Image Defect Detection", key="rel_open_image", on_click=_open_in_image_tab, args=(pick,))


def _trust_signal() -> None:
    try:
        summ = load_rel("signal", "summary")
        cal = load_rel("signal", "calibration_metrics.csv")
        sel = rd.with_expected_random(load_rel("signal", "selective_metrics.csv"))
        pol = load_rel("signal", "policy_results.csv")
        bins = load_rel("signal", "reliability_bins.csv")
        curves = load_rel("signal", "risk_coverage_curves.csv")
        nov = load_rel("signal", "novelty_results.csv")
        folds = rd.fold_policies()
    except (dd.DashboardDataError, OSError) as exc:
        st.warning(f"Signal reliability results unavailable: {exc}", icon="📁")
        return
    cp = cal[cal.scope == "pooled"].set_index("method")
    pp = pol[pol.scope == "pooled"].iloc[0]
    sw = sel[sel.scope == "mean within experiment"].set_index("score")
    th.label("Signal branch · nested leave-one-experiment-out (thresholds fitted inside training experiments)")
    with st.container(key="ws_hero_trust_sig"):
        c = st.columns(4)
        c[0].metric("Decision ECE: raw → calibrated", f"{cp.loc['raw (uncalibrated)', 'ece']:.3f} → "
                    f"{cp.loc['selected per fold', 'ece']:.3f}", border=True,
                    help="Pooled over the four held-out experiments. Calibration maps were fitted on the other "
                         "experiments' out-of-fold predictions.")
        c[1].metric("Automated coverage", pct(pp.coverage), border=True,
                    help=f"Target {summ['target_automated_coverage']:.0%} on the inner validation predictions.")
        c[2].metric("Error rate: all → automated", f"{pp.risk_all:.1%} → {pp.risk_accepted:.1%}", border=True,
                    help="Labelled windows of the held-out experiments, pooled.")
        c[3].metric("AURC within experiment: IPS / random", f"{sw.loc['inspection priority score', 'aurc']:.3f} / "
                    f"{sw.loc['random order', 'aurc']:.3f}", border=True,
                    help="Mean of the four per-experiment AURC values (lower is better).")
    rr = summ["bootstrap"]["risk_reduction_automated_vs_all"]
    per_exp = pol[pol.scope.str.startswith("experiment")]
    _findings([
        "**Calibration raises the pooled calibration error** (ECE); only experiment 1 improves slightly. The outcome "
        "differs between held-out experiments.",
        "**Prioritisation is inconsistent:** averaged over experiments the Inspection Priority Score ranks errors better "
        "than a random order, but it is close to raw confidence, and on experiment 3 it is worse than random.",
        f"**The review policy is not reliable:** it helps on experiments 2 and 4, is unclear on 1 and breaks down on 3. 95 % CI of the error reduction {rr['ci95'][0] * 100:+.1f} to "
        f"{rr['ci95'][1] * 100:+.1f} pp; across experiments the change ranges from "
        f"{(per_exp.risk_all - per_exp.risk_accepted).min() * 100:+.1f} to "
        f"{(per_exp.risk_all - per_exp.risk_accepted).max() * 100:+.1f} pp (negative = worse).",
        "**Novelty (proxy):** within each held-out experiment, flagged windows are more often wrong, but the most "
        "error-prone experiment does not look unfamiliar."])

    with st.expander("1 · Calibration of the decision confidence"):
        c1, c2 = st.columns([3, 2], gap="large")
        c1.plotly_chart(ch.reliability_diagram({k: g for k, g in bins.groupby("method", sort=False)},
                                               "Reliability diagram — held-out experiments, pooled", "window (2 ms)", 200),
                        width="stretch")
        t = cp.reset_index()[["method", "ece", "nll_bad", "mean_confidence"]]
        c2.dataframe(t.rename(columns={"ece": "ECE", "nll_bad": "NLL", "mean_confidence": "mean conf."}).style.format(
            {"ECE": "{:.3f}", "NLL": "{:.3f}", "mean conf.": "{:.1%}"}), hide_index=True, width="stretch")
        c2.caption(f"Accuracy of the decisions: {cp.loc['raw (uncalibrated)', 'accuracy']:.1%}. Maps fitted on "
                   "other experiments lower the pooled NLL but raise the pooled ECE (details in calibration_metrics.csv).")

    with st.expander("2 · Selective prediction and review policy"):
        c1, c2 = st.columns([3, 2], gap="large")
        c1.plotly_chart(ch.coverage_risk(curves, ["uncertainty (raw confidence)", "novelty", "inspection priority score"],
                                         "Coverage vs risk — held-out experiments, pooled", "window (2 ms)"),
                        width="stretch")
        c2.caption("Pooled curves also reward ranking whole experiments by difficulty; the KPI above uses the "
                   "stricter mean of the per-experiment values.")
        c2.caption("Validation-chosen per fold: " + "; ".join(
            f"exp {f['test_experiment']}: {f['uncertainty_source']} conf., w_u {f['policy']['w_u']:g}" for f in folds))
        per = pol[pol.scope.str.startswith("experiment")][["scope", "coverage", "risk_all", "risk_accepted",
                                                            "balanced_accuracy_all", "balanced_accuracy_accepted"]]
        st.dataframe(per.rename(columns={"scope": "held-out", "coverage": "automated", "risk_all": "error all",
                                         "risk_accepted": "error automated", "balanced_accuracy_all": "bal. acc. all",
                                         "balanced_accuracy_accepted": "bal. acc. automated"}).style.format(
            {c_: "{:.1%}" for c_ in ["automated", "error all", "error automated", "bal. acc. all", "bal. acc. automated"]}),
            hide_index=True, width="stretch")
        v1 = rd.v1_policy_results()
        if v1 is not None:
            p1 = v1[v1.scope == "pooled"].iloc[0]
            st.caption(f"First version (fixed calibrated uncertainty, weights 0.6/0.4): automated coverage "
                       f"{p1.coverage:.1%}, error {p1.risk_all:.1%} → {p1.risk_accepted:.1%}. Kept in "
                       "results/reliability/signal_v1_predeclared/. The uncertainty source and the weight became inner-validation "
                       "choices after its held-out results had been seen, so the results above are exploratory.")

    with st.expander("3 · Novelty: does a new experiment look unfamiliar? (proxy)"):
        n = nov[["test_experiment", "flag_rate_heldout_runs_of_training_experiments", "flag_rate_new_experiment_labelled",
                 "proxy_auroc_new_experiment_vs_unseen_training_runs", "error_rate_flagged", "error_rate_not_flagged"]]
        st.dataframe(n.rename(columns={
            "test_experiment": "held-out exp", "flag_rate_heldout_runs_of_training_experiments": "flagged, unseen runs of training exps",
            "flag_rate_new_experiment_labelled": "flagged, new experiment",
            "proxy_auroc_new_experiment_vs_unseen_training_runs": "AUROC new exp vs unseen runs",
            "error_rate_flagged": "error if flagged", "error_rate_not_flagged": "error if not flagged"}).style.format(
            {"flagged, unseen runs of training exps": "{:.1%}", "flagged, new experiment": "{:.1%}",
             "AUROC new exp vs unseen runs": "{:.3f}", "error if flagged": "{:.1%}", "error if not flagged": "{:.1%}"}),
            hide_index=True, width="stretch")
        st.caption("Proxy experiment: a held-out experiment is a real, but mild, shift. Feature-space distance cannot "
                   "detect every shift that matters for the model.")


CAL_NAMES = {"identity": "no calibration", "temperature": "temperature scaling", "platt": "Platt scaling",
             "platt_per_class": "per-class Platt scaling", "isotonic": "isotonic regression"}


def _findings(lines: list[str]) -> None:
    with st.container(border=True, key="ws_findings_trust"):
        st.markdown("##### Key findings")
        st.markdown("\n".join(f"- {s}" for s in lines))


def section_trust():
    th.eyebrow("Reliability layer · both branches, evaluated separately")
    st.subheader("Trust & Reliability")
    st.markdown("**Research question.** Can calibration, selective prediction and novelty detection flag unreliable "
                "results, so that results accepted without review contain fewer errors — and at what cost in coverage?")
    with st.expander("How to read this tab"):
        c = st.columns(5)
        for col, (head, text) in zip(c, [
                ("Model prediction", "Good/bad window or defect boxes, unchanged from the existing models."),
                ("Confidence estimate", "Raw score, or calibrated probability that the prediction is correct."),
                ("Calibration metric", "How well confidence matches observed accuracy (ECE, Brier, NLL)."),
                ("Novelty indicator", "Distance of the input's features from the training data."),
                ("Review recommendation", "Policy state + Inspection Priority Score. Never a safety guarantee.")]):
            col.markdown(f"**{head}**")
            col.caption(text)
        st.caption("All thresholds and calibration maps are fitted on validation data; every number shown is measured "
                   "on held-out data. Full method and results: results/reliability/README.md.")
    branch = st.segmented_control("Branch", ["Image branch", "Signal branch"], default="Image branch",
                                  key="rel_branch") or "Image branch"
    if branch == "Image branch":
        _trust_image()
    else:
        _trust_signal()
    with st.container(border=True, key="ws_notes_trust"):
        st.markdown("**Limitations.** All thresholds are fitted on validation data; the reported numbers are from "
                    "held-out data, but each comes from a single model and dataset. Calibration describes the "
                    "detections the model made, not the defects it missed. Novelty scores were evaluated only against "
                    "a held-out experiment (signal) and synthetic corruptions (image), not real unfamiliar welds. The "
                    "Inspection Priority Score ranks results for review; it is not a validated weld-severity score, "
                    "and no state guarantees weld quality or safety.")


# =========================================================================== layout
with st.sidebar:
    st.markdown("### WeldSense-ML")
    mode = st.radio("Mode", [REAL_MODE, SYN_MODE], key="mode",
                    help="The synthetic prototype is a separate demonstration and never mixed with real results.")
    st.divider()
    missing = None
    if mode == REAL_MODE:
        stat = dd.source_status()
        missing = stat[(~stat.found) & (stat.key != "synthetic_metrics")]
        st.caption("✅ All saved data and result files found." if missing.empty else
                   f"⚠️ {len(missing)} file(s) missing: " + ", ".join(f"`{f}`" for f in missing.file))
        st.caption("**Signal branch:** Signal Explorer, Model Performance, Quality Prediction Demo.  \n"
                   "**Image branch:** Image Defect Detection (separate dataset).  \n"
                   "**Reliability layer:** Trust & Reliability (both branches, separately).")
    st.caption("Research prototype · recorded data only · not for quality decisions.")

if mode == SYN_MODE:
    th.header("WeldSense-ML — Synthetic Prototype (archived)", "Simulated data only · kept separate from all real results",
              [("Synthetic data", "warn")])
    from src.dashboard import synthetic_view
    synthetic_view.render()
    st.stop()

th.header("WeldSense-ML",
          "Weld quality inspection from electrical signals and weld-bead images · two independent branches",
          [("Recorded data · offline", "accent"),
           ("Result files found", "ok") if missing.empty else (f"{len(missing)} result file(s) missing", "warn"),
           ("Image detector ready", "ok") if detector_weights_present() else ("Image detector not found", "warn")])

# lazy tabs: only the selected section executes on each rerun
tabs = st.tabs(SECTIONS, key="nav", on_change="rerun")
for tab, fn in zip(tabs, [section_overview, section_signals, section_performance, section_prediction,
                          section_image_detection, section_trust]):
    with tab:
        if tab.open:
            fn()
