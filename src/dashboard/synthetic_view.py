"""Archived synthetic-data prototype view (kept separate from every real-data page).

This is the original prototype dashboard, preserved for reference. Every waveform, label and metric
on this page is SIMULATED. Its label encoding (0 = Good, 1 = Bad) is the opposite of the real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import config
from src.dashboard.charts import CONFUSION_SCALE, SERIES, style
from src.features import extract_features
from src.models import artifacts_exist, load_artifacts, predict
from src.synthetic_data import DEFECT_TYPES, generate_weld, load_dataset, time_axis
from src.train import run_pipeline


@st.cache_data
def _dataset() -> dict:
    return load_dataset()


@st.cache_resource
def _artifacts():
    return load_artifacts()


def _waveform(t, current, voltage, title=""):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("Simulated current (A)", "Simulated voltage (V)"))
    ms = t * 1000
    fig.add_trace(go.Scatter(x=ms, y=current, line=dict(width=1.2, color=SERIES[0])), 1, 1)
    fig.add_trace(go.Scatter(x=ms, y=voltage, line=dict(width=1.2, color=SERIES[1])), 2, 1)
    fig.update_xaxes(title_text="Time (ms)", row=2, col=1)
    return style(fig, title, 460, legend=False)


def _confusion(cm, title):
    cm = np.array(cm)
    fig = go.Figure(go.Heatmap(z=cm, x=["Pred Good", "Pred Bad"], y=["Actual Good", "Actual Bad"], text=cm,
                               texttemplate="%{text}", colorscale=CONFUSION_SCALE,
                               showscale=False, xgap=2, ygap=2))
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, 300, legend=False)


def _retrain_button(label: str, primary: bool = False, regenerate: bool = True):
    if st.button(label, type="primary" if primary else "secondary"):
        with st.spinner("Generating synthetic welds and training prototype models..."):
            run_pipeline(regenerate=regenerate, verbose=False)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


def render() -> None:
    st.error("**SYNTHETIC PROTOTYPE — NOT REAL DATA.** " + config.SYNTHETIC_DISCLAIMER +
             " Synthetic label encoding: 0 = Good, 1 = Bad (the opposite of the real dataset). "
             "Nothing on this page may be compared with the real-data results.", icon="⚠️")

    if not (artifacts_exist() and config.SYNTHETIC_DATASET_PATH.exists()):
        st.info("No synthetic prototype artifacts found.")
        _retrain_button("Generate synthetic data & train prototype models", primary=True,
                        regenerate=not config.SYNTHETIC_DATASET_PATH.exists())
        return

    ds = _dataset()
    models, report = _artifacts()
    t = ds["time"]
    labels = np.array([config.LABEL_NAMES[int(v)] for v in ds["label"]])

    c = st.columns(4)
    c[0].metric("Synthetic welds", len(labels), border=True)
    c[1].metric("Good / Bad (simulated)", f"{(labels == 'Good').sum()} / {(labels == 'Bad').sum()}", border=True)
    c[2].metric("Simulated sample rate", f"{int(ds['sample_rate']):,} Hz", border=True)
    c[3].metric("Deliberately flipped labels", int(ds["label_flipped"].sum()), border=True)

    tab_wave, tab_results, tab_predict = st.tabs(["Synthetic waveforms", "Synthetic model results",
                                                  "Synthetic sample prediction"])
    with tab_wave:
        c1, c2 = st.columns([1, 3])
        with c1:
            filt = st.radio("Show welds labelled", ["All", "Good", "Bad"], horizontal=True, key="syn_filter")
            ids = np.arange(len(labels)) if filt == "All" else np.flatnonzero(labels == filt)
            weld_id = st.selectbox("Weld ID", ids, format_func=lambda i: f"#{i} — {labels[i]} ({ds['defect'][i]})",
                                   key="syn_weld")
            st.markdown(f"**Label (simulated):** {labels[weld_id]}  \n**Simulated defect:** `{ds['defect'][weld_id]}`"
                        f"  \n**Severity:** {ds['severity'][weld_id]:.2f}")
            if ds["label_flipped"][weld_id]:
                st.caption("This label was deliberately flipped (simulated inspection error).")
        with c2:
            st.plotly_chart(_waveform(t, ds["current"][weld_id], ds["voltage"][weld_id], f"Synthetic weld #{weld_id}"),
                            width="stretch")
        st.markdown("**Extracted prototype features**")
        st.dataframe(extract_features(ds["current"][weld_id], ds["voltage"][weld_id], int(ds["sample_rate"])).T
                     .rename(columns={0: "value"}).style.format("{:.3f}"), width="stretch")
        st.markdown("**Simulated defect distribution**")
        st.dataframe(pd.crosstab(ds["defect"], labels).reindex(columns=["Good", "Bad"], fill_value=0), width="stretch")

    with tab_results:
        st.caption(f"Synthetic random split · train {report['n_train']} welds · test {report['n_test']} welds · "
                   "positive class = Bad. These numbers reflect how separable the simulated defects are.")
        metrics = pd.DataFrame({name: {k: m[k] for k in ("accuracy", "precision", "recall", "f1")}
                                for name, m in report["models"].items()}).T
        st.dataframe(metrics.style.format("{:.4f}"), width="stretch")
        cols = st.columns(len(report["models"]))
        for col, (name, m) in zip(cols, report["models"].items()):
            col.plotly_chart(_confusion(m["confusion_matrix"], f"{name} (synthetic)"), width="stretch")

    with tab_predict:
        source = st.radio("Input source", ["Weld from held-out test set", "Generate a new synthetic weld"],
                          horizontal=True, key="syn_source")
        if source == "Weld from held-out test set":
            wid = st.selectbox("Test weld ID", report["test_indices"], format_func=lambda i: f"#{i}", key="syn_test_id")
            current, voltage, actual = ds["current"][wid], ds["voltage"][wid], labels[wid]
            info, t_pred, sr = f"Simulated defect: `{ds['defect'][wid]}`", t, int(ds["sample_rate"])
        else:
            c1, c2, c3, c4 = st.columns(4)
            quality = c1.selectbox("Quality to simulate", ["Good", "Bad"], key="syn_quality")
            defect = c2.selectbox("Defect type", DEFECT_TYPES, disabled=quality == "Good", key="syn_defect")
            severity = c3.slider("Severity", 0.0, 1.0, 0.5, 0.05, disabled=quality == "Good", key="syn_sev")
            seed = c4.number_input("Random seed", 0, 1_000_000, 7, step=1, key="syn_seed")
            weld = generate_weld(np.random.default_rng(int(seed)), quality,
                                 defect=defect if quality == "Bad" else None,
                                 severity=severity if quality == "Bad" else None)
            current, voltage, actual = weld["current"], weld["voltage"], quality
            info = f"Simulated: {quality}" + (f", `{defect}` at severity {severity:.2f}" if quality == "Bad" else "")
            t_pred, sr = time_axis(), config.SAMPLE_RATE_HZ
        st.plotly_chart(_waveform(t_pred, current, voltage, "Simulated input"), width="stretch")
        preds = predict(models, extract_features(current, voltage, sr))
        st.markdown(f"**Ground truth (synthetic):** {actual} · {info}")
        pcols = st.columns(len(preds))
        for col, row in zip(pcols, preds.itertuples()):
            ok = "matches" if row.prediction == actual else "does not match"
            col.metric(row.model, row.prediction, help=f"Synthetic prediction ({ok} the synthetic label)", border=True)
            col.progress(row.p_bad, text=f"P(Bad) = {row.p_bad:.2%} (synthetic model)")

    with st.expander("Regenerate the synthetic prototype (overwrites results/metrics.json and results/models/)"):
        st.caption("Affects only synthetic prototype files. Real-data results are never touched.")
        _retrain_button("Regenerate synthetic data & retrain prototype")
