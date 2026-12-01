"""Plotly figure builders for the real-data dashboard (dark theme, one y-axis per plot).

Only colours, fonts and margins are theme-specific; data, traces and values are unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Reference palette (dataviz skill), dark steps, validated on the navy chart surface #111a2b:
# blue/orange adjacent CVD ΔE 26.8, contrast >= 3:1. Bad/Good are status colours (red/green are not
# CVD-separable), so they always come with a legend, hover text or caption naming the class.
SERIES = ["#3987e5", "#d95926"]                 # slot 1 blue, slot 2 orange (dark steps)
EMPHASIS_MUTED = "#5b6b84"                      # de-emphasised comparison series
CLASS_COLORS = {"Bad": "#d03b3b", "Good": "#0ca30c", "Unlabelled": "#7d8aa0"}
SURFACE, PAGE = "#111a2b", "#0b1220"
INK, INK_2, MUTED = "#e6edf7", "#a9b6c9", "#8593a9"
GRID, AXIS = "#1f2b42", "#33425e"
ACCENT = "#38bdf8"                              # selection highlight (matches the UI accent)
HOVER_BG = "#1a2741"
FONT = '"Source Sans", "Source Sans Pro", system-ui, "Segoe UI", sans-serif'
# sequential blue: near-zero recedes toward the surface, high values brighten (dark-mode direction)
CONFUSION_SCALE = [[0, "#17233a"], [0.5, "#1c5cab"], [1, "#3987e5"]]
DIVERGING_MID = "#2a3446"                       # neutral grey-navy midpoint (no hue)
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision (bad)", "recall": "Recall (bad)",
                 "f1": "F1 (bad)", "balanced_accuracy": "Balanced accuracy"}


def style(fig: go.Figure, title: str = "", height: int = 360, unit: str | None = None,
          legend: bool = True) -> go.Figure:
    full = title if not unit else f"{title}<br><span style='font-size:12px;color:{INK_2}'>Unit: {unit}</span>"
    fig.update_layout(
        title=dict(text=full, x=0, xanchor="left", font=dict(size=15, color=INK)),
        height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=12, color=INK_2),
        margin=dict(t=70 if unit else 50, b=95 if legend else 45, l=60, r=20),
        # legend below the plot so it never collides with titles, unit lines or subplot titles
        showlegend=legend, legend=dict(orientation="h", yref="container", y=0.01, yanchor="bottom",
                                       x=0, xanchor="left", traceorder="normal",
                                       font=dict(color=INK_2), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=HOVER_BG, font=dict(family=FONT, color=INK), bordercolor=AXIS),
        bargap=0.25, bargroupgap=0.08,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, linecolor=AXIS, zeroline=False)
    return fig


def _bar_marker(color: str) -> dict:
    return dict(color=color, line=dict(color=SURFACE, width=2), cornerradius=4)


# --------------------------------------------------------------------------- dataset
def label_by_experiment(t: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for lab in ["Bad", "Good", "Unlabelled"]:
        fig.add_bar(y=[f"Exp {e}" for e in t.index], x=t[lab], name=lab, orientation="h",
                    marker=dict(color=CLASS_COLORS[lab], line=dict(color=SURFACE, width=2)),
                    hovertemplate=f"%{{y}} · {lab}: %{{x:,}} windows<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title="Windows (2 ms each)", showgrid=True, gridcolor=GRID, tickformat=",")
    return style(fig, "Windows per experiment by label", 300, unit="window (2 ms)")


# --------------------------------------------------------------------------- signals
def waveform(current: np.ndarray, voltage: np.ndarray, fs: int, first_row: int, n_rows: int,
             labels: list[str], title: str) -> go.Figure:
    t_ms = np.arange(len(current)) / fs * 1000
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("Current (A)", "Voltage (V)"))
    fig.add_trace(go.Scatter(x=t_ms, y=current, name="Current", mode="lines", line=dict(width=1.6, color=SERIES[0]),
                             hovertemplate="t = %{x:.3f} ms<br>I = %{y:.2f} A<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=t_ms, y=voltage, name="Voltage", mode="lines", line=dict(width=1.6, color=SERIES[1]),
                             hovertemplate="t = %{x:.3f} ms<br>V = %{y:.2f} V<extra></extra>"), 2, 1)
    win_ms = 200 / fs * 1000
    for k in range(1, n_rows):
        for r in (1, 2):
            fig.add_vline(x=k * win_ms, line=dict(color=AXIS, width=1), row=r, col=1)
    if n_rows > 1:
        for k, lab in enumerate(labels):
            fig.add_annotation(x=(k + 0.5) * win_ms, y=1.0, yref="y domain", text=lab, showarrow=False,
                               font=dict(size=10, color=INK_2), yanchor="bottom", row=1, col=1)
    fig.update_xaxes(title_text="Time from start of first selected window (ms)", row=2, col=1)
    fig.update_yaxes(title_text="A", row=1, col=1)
    fig.update_yaxes(title_text="V", row=2, col=1)
    for a in fig.layout.annotations[:2]:
        a.update(font=dict(size=12, color=INK), x=0, xanchor="left")
    return style(fig, title, 520, legend=False)


def run_timeline(run_df: pd.DataFrame, selected_pos: int, n_sel: int,
                 p_bad: dict[str, np.ndarray] | None = None, title: str = "") -> go.Figure:
    """Label strip along a run (+ optional held-out P(bad) lines per model)."""
    code = run_df.label.map({0: 0, 1: 1, -1: 2}).to_numpy()
    names = run_df.label.map({0: "Bad", 1: "Good", -1: "Unlabelled"}).to_numpy()
    x = run_df.pos_in_run.to_numpy()
    rows = 2 if p_bad else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.22, 0.78] if p_bad else [1.0])
    scale = [[0, CLASS_COLORS["Bad"]], [0.333, CLASS_COLORS["Bad"]], [0.333, CLASS_COLORS["Good"]],
             [0.667, CLASS_COLORS["Good"]], [0.667, CLASS_COLORS["Unlabelled"]], [1, CLASS_COLORS["Unlabelled"]]]
    fig.add_trace(go.Heatmap(z=[code], x=x, y=["Label"], zmin=0, zmax=2, colorscale=scale, showscale=False,
                             customdata=[names], hovertemplate="window %{x}: %{customdata}<extra></extra>"), 1, 1)
    if p_bad:
        for i, (model, vals) in enumerate(p_bad.items()):
            fig.add_trace(go.Scatter(x=x, y=vals, name=model, mode="lines", line=dict(width=1.4, color=SERIES[i]),
                                     hovertemplate=f"{model}<br>window %{{x}}: P(bad) = %{{y:.3f}}<extra></extra>"),
                          2, 1)
        fig.add_hline(y=0.5, line=dict(color=MUTED, width=1), row=2, col=1)
        fig.update_yaxes(title_text="P(bad)", range=[0, 1.02], row=2, col=1)
    for r in range(1, rows + 1):
        fig.add_vrect(x0=selected_pos - 0.5, x1=selected_pos + n_sel - 0.5, fillcolor=ACCENT, opacity=0.28,
                      line=dict(color=ACCENT, width=1), row=r, col=1)
    fig.update_xaxes(title_text="Window position within run (each = 2 ms)", row=rows, col=1)
    return style(fig, title, 420 if p_bad else 220, legend=bool(p_bad))


TIMELINE_NOTE = ("Label strip: red = bad · green = good · grey = unlabelled (−1). "
                 "The cyan band marks the selected window(s).")


def probability_bars(p_good: float, p_bad: float) -> go.Figure:
    """Two horizontal bars: model probability of each class (sums to 1)."""
    fig = go.Figure()
    for name, p in (("Good", p_good), ("Bad", p_bad)):
        fig.add_bar(y=[name], x=[p], orientation="h", name=name, marker=_bar_marker(CLASS_COLORS[name]),
                    text=[f"{p:.1%}"], textposition="outside", cliponaxis=False,
                    textfont=dict(size=13, color=INK), hovertemplate=f"P({name}) = %{{x:.4f}}<extra></extra>")
    fig.add_vline(x=0.5, line=dict(color=MUTED, width=1, dash="dot"))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%", showgrid=True, gridcolor=GRID, title="Model probability")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig = style(fig, "Class probabilities", 200, legend=False)
    fig.update_layout(margin=dict(t=40, b=45, l=60, r=30), bargap=0.35)
    return fig


# --------------------------------------------------------------------------- performance
def metric_bars(agg: pd.DataFrame, series_col: str, series_order: list[str], title: str, unit: str,
                metrics=("balanced_accuracy", "f1", "precision", "recall", "accuracy"), prefix="pooled_",
                colors: list[str] | None = None) -> go.Figure:
    colors = colors or SERIES
    fig = go.Figure()
    for i, s in enumerate(series_order):
        row = agg[agg[series_col] == s].iloc[0]
        vals = [row[prefix + m] for m in metrics]
        fig.add_bar(x=[METRIC_LABELS[m] for m in metrics], y=vals, name=s, marker=_bar_marker(colors[i]),
                    text=[f"{v:.2%}" for v in vals], textposition="outside", textfont=dict(size=10, color=INK_2),
                    hovertemplate=f"{s}<br>%{{x}}: %{{y:.2%}}<extra></extra>", cliponaxis=False)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.08], title="Score", tickformat=".0%")
    return style(fig, title, 380, unit=unit)


def per_experiment_bars(df: pd.DataFrame, series_col: str, series_order: list[str], value: str, title: str,
                        unit: str, colors: list[str] | None = None, exp_col: str = "test_experiment") -> go.Figure:
    colors = colors or SERIES
    fig = go.Figure()
    for i, s in enumerate(series_order):
        d = df[df[series_col] == s].sort_values(exp_col)
        fig.add_bar(x=[f"Exp {e}" for e in d[exp_col]], y=d[value], name=s, marker=_bar_marker(colors[i]),
                    text=[f"{v:.2%}" for v in d[value]], textposition="outside", textfont=dict(size=10, color=INK_2),
                    hovertemplate=f"{s}<br>Held-out %{{x}}: %{{y:.2%}}<extra></extra>", cliponaxis=False)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.08], title=METRIC_LABELS.get(value, value), tickformat=".0%")
    fig.update_xaxes(title="Held-out experiment")
    return style(fig, title, 360, unit=unit)


def confusion_heatmap(cm: np.ndarray, title: str) -> go.Figure:
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    text = [[f"{cm[i, j]:,}<br><span style='font-size:11px'>{row_pct[i, j]:.1%} of actual</span>"
             for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=row_pct, x=["Predicted bad", "Predicted good"], y=["Actual bad", "Actual good"], text=text,
        texttemplate="%{text}", zmin=0, zmax=1, showscale=False,
        colorscale=CONFUSION_SCALE,
        hovertemplate="%{y} → %{x}<br>%{text}<extra></extra>", xgap=2, ygap=2))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="bottom")
    fig.update_traces(textfont=dict(size=13))
    return style(fig, title, 300, legend=False)


# --------------------------------------------------------------------------- semi-supervised
def paired_dots(df: pd.DataFrame, x: str, y_a: str, y_b: str, name_a: str, name_b: str, title: str,
                y_title: str, unit: str) -> go.Figure:
    """Dot + connector comparison (y-axis not forced to zero: dots encode position, not length)."""
    fig = go.Figure()
    for _, r in df.iterrows():
        fig.add_trace(go.Scatter(x=[r[x], r[x]], y=[r[y_a], r[y_b]], mode="lines",
                                 line=dict(color=AXIS, width=2), hoverinfo="skip", showlegend=False))
    # label the lower dot of each pair below it and the higher one above it, so labels never overlap
    a_lower = (df[y_a] <= df[y_b]).to_numpy()
    for col, name, c in [(y_a, name_a, SERIES[0]), (y_b, name_b, SERIES[1])]:
        lower = a_lower if col == y_a else ~a_lower
        fig.add_trace(go.Scatter(x=df[x], y=df[col], mode="markers+text", name=name,
                                 marker=dict(size=11, color=c, line=dict(color=SURFACE, width=2)),
                                 text=[f"{v:.2%}" for v in df[col]],
                                 textposition=["bottom center" if lo_ else "top center" for lo_ in lower],
                                 textfont=dict(size=10, color=INK_2),
                                 hovertemplate=f"{name}<br>%{{x}}: %{{y:.2%}}<extra></extra>"))
    lo = float(min(df[y_a].min(), df[y_b].min())); hi = float(max(df[y_a].max(), df[y_b].max()))
    pad = max(0.008, (hi - lo) * 0.45)
    fig.update_yaxes(range=[lo - pad, hi + pad], title=y_title, tickformat=".1%")
    fig.update_xaxes(title="Labelled fraction of training windows", type="category", range=[-0.5, len(df) - 0.5])
    return style(fig, title, 360, unit=unit)


def delta_heatmap(w: pd.DataFrame, pooled: pd.Series, value: str, title: str, unit: str) -> go.Figure:
    piv = w.pivot(index="test_experiment", columns="fraction", values=value)
    cols = sorted(piv.columns, key=lambda s: int(s.rstrip("%")))
    piv = piv[cols]
    z = 100 * np.vstack([piv.to_numpy(), pooled.reindex(cols).to_numpy()[None, :]])      # percentage points
    ylab = [f"Held-out exp {e}" for e in piv.index] + ["Pooled (all 4)"]
    lim = max(2.0, float(np.nanmax(np.abs(z))))
    fig = go.Figure(go.Heatmap(
        z=z, x=cols, y=ylab, zmin=-lim, zmax=lim, xgap=2, ygap=2,
        colorscale=[[0, "#d03b3b"], [0.5, DIVERGING_MID], [1, SERIES[0]]],
        text=[[f"{v:+.2f}" for v in row] for row in z], texttemplate="%{text}",
        colorbar=dict(title=dict(text="Δ pp", side="right"), thickness=10, tickformat="+.1f"),
        hovertemplate="%{y} · %{x} labelled<br>Δ = %{z:+.2f} percentage points<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Labelled fraction", type="category")
    return style(fig, title, 360, unit=unit, legend=False)


def pseudo_label_bars(ps: pd.DataFrame) -> go.Figure:
    exps = sorted(ps.test_experiment.unique())
    fig = make_subplots(rows=1, cols=len(exps), shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[f"Held-out exp {e}" for e in exps])
    for j, e in enumerate(exps, 1):
        d = ps[ps.test_experiment == e].sort_values("labelled_fraction")
        for lab, col in [("Bad", "pseudo_bad"), ("Good", "pseudo_good")]:
            fig.add_bar(x=d.fraction, y=d[col], name=f"Pseudo-labelled {lab.lower()}", legendgroup=lab,
                        showlegend=j == 1, marker=dict(color=CLASS_COLORS[lab], line=dict(color=SURFACE, width=2)),
                        customdata=np.c_[d.unlabelled_pool, d.accepted_share_of_pool],
                        hovertemplate=(f"{lab}: %{{y:,}}<br>pool: %{{customdata[0]:,}} unlabelled windows"
                                       "<br>accepted share of pool: %{customdata[1]:.1%}<extra></extra>"),
                        row=1, col=j)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Pseudo-labels accepted", tickformat=",", row=1, col=1)
    for a in fig.layout.annotations:
        a.update(font=dict(size=12, color=INK))
    fig.update_xaxes(title_text="Labelled fraction", type="category")
    fig = style(fig, "Pseudo-labels accepted from the training experiments' unlabelled pool", 440,
                unit="window (2 ms) · pseudo-labels are model outputs, not ground truth")
    fig.update_layout(margin=dict(t=110))       # room for the subplot titles below the unit line
    return fig


# --------------------------------------------------------------------------- run level
def within_run_strip(wr: pd.DataFrame, cat_col: str, order: list[str], title: str, unit: str) -> go.Figure:
    fig = go.Figure()
    rng = np.random.default_rng(0)             # fixed vertical jitter only (display), not data
    for i, c in enumerate(order):
        d = wr[wr[cat_col] == c]
        jitter = rng.uniform(-0.18, 0.18, len(d))
        fig.add_trace(go.Scatter(
            x=d.difference_pts, y=np.full(len(d), i) + jitter, mode="markers", name=c, showlegend=False,
            marker=dict(size=8, color=SERIES[0], opacity=0.75, line=dict(color=SURFACE, width=1)),
            customdata=np.c_[d.exp_id, d.welding_run_id],
            hovertemplate=(f"{c}<br>exp %{{customdata[0]}}, run %{{customdata[1]}}"
                           "<br>difference = %{x:.2f} pts<extra></extra>")))
        med = float(d.difference_pts.median())
        fig.add_trace(go.Scatter(x=[med, med], y=[i - 0.32, i + 0.32], mode="lines", showlegend=False,
                                 line=dict(color=INK, width=2), hovertemplate=f"{c}<br>median {med:.2f} pts<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order, autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Predicted-bad % on bad segments minus on good segments of the same run (pts)",
                     showgrid=True, gridcolor=GRID)
    return style(fig, title, 120 + 70 * len(order), unit=unit, legend=False)


def run_fraction_scatter(rs: pd.DataFrame, model: str) -> go.Figure:
    d = rs[(rs.model == model) & (rs.labelled_windows > 0)]
    comp_names = {"mixed": "Mixed", "all_bad": "All bad", "all_good": "All good"}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color=AXIS, width=1),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=100 * d.actual_bad_fraction_labelled, y=d.predicted_bad_pct_labelled, mode="markers",
        marker=dict(size=9, color=SERIES[0], opacity=0.8, line=dict(color=SURFACE, width=1)), showlegend=False,
        customdata=np.c_[d.exp_id, d.welding_run_id, d.label_composition.map(comp_names), d.labelled_windows],
        hovertemplate=("exp %{customdata[0]}, run %{customdata[1]} (%{customdata[2]})<br>"
                       "actual bad: %{x:.1f}% · predicted bad: %{y:.1f}%<br>%{customdata[3]:,} labelled windows"
                       "<extra></extra>")))
    fig.update_xaxes(title="Actual bad % of the run's labelled windows", range=[-3, 103], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title="Predicted bad % (held-out model)", range=[-3, 103])
    return style(fig, f"Actual vs predicted bad share per run — {model}, 14 features", 400,
                 unit="run (each dot = one run with labels); diagonal = perfect agreement", legend=False)


# --------------------------------------------------------------------------- reliability layer
# At most three coloured series per chart (palette slots 1-3 validate all-pairs on the dark surface);
# reference lines (perfect calibration, random order) are muted grey and dashed, always named.
SERIES3 = ["#3987e5", "#d95926", "#199e70"]


def reliability_diagram(bins: dict[str, pd.DataFrame], title: str, unit: str, min_count: int = 20) -> go.Figure:
    """Empirical accuracy vs mean confidence per bin (bins with < min_count items are not drawn)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                             line=dict(color=EMPHASIS_MUTED, width=1.5, dash="dash"), hoverinfo="skip"))
    for i, (name, t) in enumerate(bins.items()):
        t = t[t.n >= min_count]
        fig.add_trace(go.Scatter(x=t.mean_conf, y=t.accuracy, mode="lines+markers", name=name,
                                 line=dict(color=SERIES3[i], width=2), marker=dict(size=8, line=dict(color=SURFACE, width=2)),
                                 customdata=t.n, hovertemplate=f"{name}<br>mean confidence %{{x:.3f}}<br>"
                                 "observed accuracy %{y:.3f}<br>%{customdata:,} items<extra></extra>"))
    fig.update_xaxes(title="Mean predicted confidence in bin", range=[0, 1.02], tickformat=".0%", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title="Observed accuracy in bin", range=[0, 1.02], tickformat=".0%")
    return style(fig, title, 380, unit=unit)


def coverage_risk(curves: pd.DataFrame, order: list[str], title: str, unit: str, random_name: str = "random order",
                  risk_label: str = "Error rate among accepted") -> go.Figure:
    """Selective risk vs coverage; each named score in `order` gets a palette slot, random is the reference."""
    fig = go.Figure()
    for i, name in enumerate(order):
        c = curves[curves.score == name].sort_values("coverage")
        fig.add_trace(go.Scatter(x=c.coverage, y=c.risk, mode="lines", name=name, line=dict(color=SERIES3[i], width=2),
                                 hovertemplate=f"{name}<br>coverage %{{x:.1%}}<br>risk %{{y:.3f}}<extra></extra>"))
    r = curves[curves.score == random_name].sort_values("coverage")
    if len(r):
        fig.add_trace(go.Scatter(x=r.coverage, y=r.risk, mode="lines", name="Random order (one shuffle)",
                                 line=dict(color=EMPHASIS_MUTED, width=1.5, dash="dash"),
                                 hovertemplate="random order<br>coverage %{x:.1%}<br>risk %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="Coverage (share of items accepted without review)", range=[0, 1.01], tickformat=".0%",
                     showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title=risk_label, rangemode="tozero")
    return style(fig, title, 400, unit=unit)


def confidence_hist(values: pd.DataFrame, col: str, title: str, unit: str) -> go.Figure:
    """Overlaid histograms of confidence for correct vs incorrect items (values.correct in {0,1})."""
    fig = go.Figure()
    for i, (lab, name) in enumerate([(1, "Correct detections"), (0, "Incorrect detections")]):
        v = values.loc[values.correct == lab, col]
        fig.add_trace(go.Histogram(x=v, name=f"{name} ({len(v):,})", xbins=dict(start=0, end=1.0001, size=0.05),
                                   marker=dict(color=SERIES3[i], line=dict(color=SURFACE, width=1)), opacity=0.75,
                                   hovertemplate=f"{name}<br>confidence %{{x}}<br>%{{y:,}} detections<extra></extra>"))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="Confidence", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="Detections", tickformat=",")
    return style(fig, title, 340, unit=unit)


def flag_rate_bars(df: pd.DataFrame, x: str, y: str, title: str, unit: str, ref: float | None = None) -> go.Figure:
    fig = go.Figure(go.Bar(x=df[x], y=df[y], marker=_bar_marker(SERIES3[0]), text=[f"{v:.0%}" for v in df[y]],
                           textposition="outside", cliponaxis=False, textfont=dict(size=11, color=INK_2),
                           hovertemplate="%{x}<br>%{y:.1%}<extra></extra>", name=y))
    if ref is not None:
        fig.add_hline(y=ref, line=dict(color=EMPHASIS_MUTED, width=1.5, dash="dash"),
                      annotation_text=f"design rate {ref:.0%}", annotation_font=dict(color=INK_2, size=11))
    fig.update_yaxes(title="Share flagged as unfamiliar", tickformat=".0%", range=[0, 1.1])
    return style(fig, title, 360, unit=unit, legend=False)