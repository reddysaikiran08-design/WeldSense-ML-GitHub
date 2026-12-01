"""Dashboard presentation layer: dark industrial theme CSS and small HTML helpers.

Presentation only. Nothing here reads results or computes values; callers pass in already-formatted
text. Base colours come from .streamlit/config.toml; this file adds card, chip and spacing styles and
targets only Streamlit's stable `data-testid` hooks and `st-key-*` container classes.
"""

from __future__ import annotations

import html

import streamlit as st

ACCENT = "#38bdf8"
# same colours as the boxes drawn by src.image_detection.inference.CLASS_COLORS (checked in tests)
CLASS_HEX = {"pore": "#2a78d6", "deposit": "#eb6834", "discontinuity": "#1baf7a", "stain": "#eda100"}

_CSS = """
<style>
:root {
  --ws-page: #0b1220; --ws-surface: #111a2b; --ws-raised: #16223a; --ws-border: #24324c;
  --ws-ink: #e6edf7; --ws-ink-2: #a9b6c9; --ws-muted: #8593a9; --ws-accent: #38bdf8;
  --ws-accent-soft: rgba(56,189,248,0.12); --ws-good: #22c55e; --ws-warn: #fab219;
}
.block-container, [data-testid="stMainBlockContainer"] {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1400px;}
[data-testid="stHeader"] {background: transparent;}
h1, h2, h3, h4, h5 {letter-spacing: -0.01em;}
[data-testid="stCaptionContainer"], .stCaption {color: var(--ws-ink-2);}

/* ---------- header bar ---------- */
.ws-header {display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.8rem 1.5rem;
  padding: 0.95rem 1.25rem; margin: 0 0 0.6rem 0; border: 1px solid var(--ws-border); border-radius: 0.8rem;
  background: linear-gradient(180deg, #121c30 0%, #0f1829 100%);}
.ws-brand {display: flex; align-items: center; gap: 0.85rem; min-width: 0;}
.ws-mark {width: 2.3rem; height: 2.3rem; border-radius: 0.55rem; flex: none; display: grid; place-items: center;
  background: var(--ws-accent-soft); border: 1px solid rgba(56,189,248,0.35); color: var(--ws-accent);
  font-weight: 700; font-size: 1.05rem;}
.ws-title {font-size: 1.45rem; font-weight: 700; color: var(--ws-ink); line-height: 1.15; margin: 0;}
.ws-tagline {font-size: 0.88rem; color: var(--ws-ink-2); margin: 0.12rem 0 0 0; line-height: 1.3;}
.ws-chips {display: flex; flex-wrap: wrap; gap: 0.4rem;}
.ws-chip {display: inline-flex; align-items: center; gap: 0.38rem; padding: 0.2rem 0.62rem; border-radius: 999px;
  font-size: 0.78rem; font-weight: 600; line-height: 1.5; white-space: nowrap; color: var(--ws-ink-2);
  border: 1px solid var(--ws-border); background: var(--ws-raised);}
.ws-chip .dot {width: 0.45rem; height: 0.45rem; border-radius: 50%; background: var(--ws-muted); flex: none;}
.ws-chip.ok .dot {background: var(--ws-good);}
.ws-chip.warn {color: #fcd679; border-color: rgba(250,178,25,0.4);}
.ws-chip.warn .dot {background: var(--ws-warn);}
.ws-chip.accent {color: #bae6fd; border-color: rgba(56,189,248,0.4); background: var(--ws-accent-soft);}
.ws-chip.accent .dot {background: var(--ws-accent);}
.ws-chip.serious {color: #f6b49a; border-color: rgba(236,131,90,0.45);}
.ws-chip.serious .dot {background: #ec835a;}
.ws-state {font-size: 0.95rem; padding: 0.3rem 0.8rem;}

/* ---------- section intro ---------- */
.ws-eyebrow {font-size: 0.72rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--ws-accent); margin: 0.6rem 0 -0.35rem 0;}
.ws-label {font-size: 0.76rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase;
  color: var(--ws-muted); margin: 0.9rem 0 0.35rem 0;}

/* ---------- tabs ---------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap: 0.25rem; border-bottom: 1px solid var(--ws-border);
  overflow-x: auto; scrollbar-width: thin;}
[data-testid="stTabs"] [role="tab"] {padding: 0.55rem 0.95rem; border-radius: 0.5rem 0.5rem 0 0;}
[data-testid="stTabs"] [role="tab"] p {font-size: 0.95rem; font-weight: 600; color: var(--ws-ink-2);}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {background: var(--ws-accent-soft);}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {color: var(--ws-ink);}
[data-testid="stTabs"] [role="tab"]:hover p {color: var(--ws-ink);}

/* ---------- KPI cards (st.metric with border=True) ---------- */
[data-testid="stCheckbox"] [data-testid="stMarkdownContainer"] {overflow: visible; text-overflow: clip;}
[data-testid="stCheckbox"] [data-testid="stMarkdownContainer"] p {white-space: normal;}
[data-testid="stMetric"] {background: var(--ws-surface); padding: 0.85rem 1rem 0.8rem 1rem;}
[data-testid="stMetricLabel"] p {font-size: 0.78rem; font-weight: 600; letter-spacing: 0.03em; color: var(--ws-ink-2);
  white-space: normal; line-height: 1.25; word-break: normal !important; overflow-wrap: normal !important;}
[data-testid="stMetricValue"] {font-size: 1.6rem; font-variant-numeric: tabular-nums; color: var(--ws-ink);}
/* never hide digits behind an ellipsis: wrap at spaces instead, and shrink text in narrow cards */
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"],
[data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] {overflow: visible !important; text-overflow: clip !important;}
[data-testid="stMetricValue"] p {white-space: normal !important; word-break: normal !important;
  overflow-wrap: normal !important; line-height: 1.15;}
[class*="st-key-ws_hero"] [data-testid="stMetric"] {background: linear-gradient(180deg, #13223a 0%, #111a2b 100%);
  border-top: 2px solid var(--ws-accent);}
[class*="st-key-ws_hero"] [data-testid="stMetricValue"] {font-size: 2.15rem; color: #7dd3fc;}

/* ---------- bordered panels, charts, expanders ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {background: var(--ws-surface);}
[class*="st-key-ws_panel"] {background: var(--ws-surface);}
[class*="st-key-ws_controls"] {background: #0f1829;}
[class*="st-key-ws_notes"] {background: #0f1829 !important; border-left: 3px solid var(--ws-muted) !important;}
[class*="st-key-ws_notes"] p {color: var(--ws-ink-2); font-size: 0.9rem;}
[data-testid="stPlotlyChart"] {background: var(--ws-surface); border: 1px solid var(--ws-border);
  border-radius: 0.7rem; padding: 0.35rem 0.45rem; overflow: hidden;}
[class*="st-key-ws_panel"] [data-testid="stPlotlyChart"] {border: none; padding: 0;}
[data-testid="stExpander"] details {background: var(--ws-surface); border-color: var(--ws-border);}
[data-testid="stExpander"] summary p {font-weight: 600;}
[data-testid="stImage"] img {border-radius: 0.45rem; border: 1px solid var(--ws-border);}
[data-testid="stImageCaption"] {color: var(--ws-ink-2);}
[data-testid="stDataFrame"] {border-radius: 0.5rem;}
hr {border-color: var(--ws-border) !important;}

/* ---------- finding list ---------- */
[class*="st-key-ws_findings"] li {margin-bottom: 0.4rem; color: var(--ws-ink);}
[class*="st-key-ws_findings"] li::marker {color: var(--ws-accent);}

/* ---------- defect class accents (image tab) ---------- */
""" + "\n".join(
    f'[class*="st-key-ws_cls_{c}"] [data-testid="stMetric"] {{border-left: 4px solid {h};}}'
    for c, h in CLASS_HEX.items()) + """
[class*="st-key-ws_cls_"] [data-testid="stMetric"] {padding-left: 0.75rem; padding-right: 0.5rem;}
.ws-swatch {display: inline-block; width: 0.7rem; height: 0.7rem; border-radius: 2px; margin-right: 0.35rem;
  vertical-align: -0.05rem;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {border-right: 1px solid var(--ws-border);}

/* ---------- narrow screens ---------- */
/* laptop widths with the sidebar open leave ~550-750 px for content: tighter cards, smaller numbers */
@media (max-width: 1280px) {
  [data-testid="stMetric"] {padding: 0.6rem 0.65rem 0.6rem 0.7rem;}
  [data-testid="stMetricValue"] {font-size: 1.15rem;}
  [class*="st-key-ws_hero"] [data-testid="stMetricValue"] {font-size: 1.35rem;}
  [data-testid="stMetricLabel"] p {font-size: 0.72rem; letter-spacing: 0.01em;}
}
@media (max-width: 1100px) {
  [data-testid="stMetricValue"] {font-size: 1.05rem;}
  [class*="st-key-ws_hero"] [data-testid="stMetricValue"] {font-size: 1.2rem;}
}
@media (max-width: 900px) {
  .block-container, [data-testid="stMainBlockContainer"] {padding-left: 1rem; padding-right: 1rem;}
  .ws-header {padding: 0.8rem 0.9rem;}
  .ws-title {font-size: 1.25rem;}
  [class*="st-key-ws_hero"] [data-testid="stMetricValue"] {font-size: 1.5rem;}
}
/* phones: Streamlit stacks every column full width; keep KPI and count rows as compact 2-3-up grids */
@media (max-width: 640px) {
  [class*="st-key-ws_hero"] [data-testid="stHorizontalBlock"],
  [class*="st-key-ws_counts"] [data-testid="stHorizontalBlock"] {flex-flow: row wrap !important; gap: 0.5rem !important;}
  [class*="st-key-ws_hero"] [data-testid="stColumn"] {flex: 1 1 calc(50% - 0.5rem) !important; min-width: calc(50% - 0.5rem) !important;}
  [class*="st-key-ws_counts"] [data-testid="stColumn"] {flex: 1 1 calc(33% - 0.5rem) !important; min-width: calc(33% - 0.5rem) !important;}
  [class*="st-key-ws_hero"] [data-testid="stMetric"], [class*="st-key-ws_counts"] [data-testid="stMetric"] {padding: 0.55rem 0.6rem;}
  [class*="st-key-ws_counts"] [data-testid="stMetricValue"] {font-size: 1.05rem;}
  /* wide weld-bead strips (about 4:1) would be ~80 px tall: keep them readable and scroll sideways instead */
  .st-key-ws_imgview_wide {overflow-x: auto; -webkit-overflow-scrolling: touch;}
  .st-key-ws_imgview_wide [data-testid="stImage"], .st-key-ws_imgview_wide [data-testid="stImageContainer"] {
    width: max-content !important; max-width: none !important; align-items: flex-start !important;
    justify-content: flex-start !important; margin: 0 !important;}
  .st-key-ws_imgview_wide img {width: 760px !important; max-width: none !important;}
  .st-key-ws_imgview_wide [data-testid="stFullScreenFrame"] > div {justify-content: flex-start !important;}
}
</style>
"""


def inject() -> None:
    """Add the theme CSS once per page run."""
    st.markdown(_CSS, unsafe_allow_html=True)


def chip(text: str, kind: str = "") -> str:
    """HTML for one status chip; kind is '', 'ok', 'warn' or 'accent'."""
    return f"<span class='ws-chip {kind}'><span class='dot'></span>{html.escape(text)}</span>"


def header(title: str, tagline: str, chips: list[tuple[str, str]]) -> None:
    st.markdown(
        "<div class='ws-header'><div class='ws-brand'><div class='ws-mark'>W</div><div>"
        f"<p class='ws-title'>{html.escape(title)}</p><p class='ws-tagline'>{html.escape(tagline)}</p></div></div>"
        f"<div class='ws-chips'>{''.join(chip(t, k) for t, k in chips)}</div></div>",
        unsafe_allow_html=True)


def eyebrow(text: str) -> None:
    """Small uppercase context line above a section title (e.g. which branch the section belongs to)."""
    st.markdown(f"<p class='ws-eyebrow'>{html.escape(text)}</p>", unsafe_allow_html=True)


def label(text: str) -> None:
    """Small uppercase group label above a row of cards or controls."""
    st.markdown(f"<p class='ws-label'>{html.escape(text)}</p>", unsafe_allow_html=True)


def swatch_legend(items: dict[str, str]) -> str:
    """Inline HTML legend: colour square + name for each item (names always shown, never colour alone)."""
    return " &nbsp; ".join(f"<span class='ws-swatch' style='background:{h}'></span>{html.escape(n)}"
                           for n, h in items.items())


# result states of the reliability layer -> chip style. "Automated" is deliberately neutral (not green):
# it means no flag was raised, never that the weld or the prediction is known to be good.
_STATE_KIND = {"Automated result — review not currently flagged": "", "Review recommended": "warn",
               "Uncertain result": "warn", "Unfamiliar input": "serious"}


def state_badge(state: str) -> str:
    """HTML chip for a reliability state (text always shown; colour is secondary)."""
    return f"<span class='ws-chip ws-state {_STATE_KIND.get(state, '')}'><span class='dot'></span>{html.escape(state)}</span>"