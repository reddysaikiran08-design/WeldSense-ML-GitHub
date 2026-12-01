"""Read-only loaders for the reliability-layer results (results/reliability/). Nothing is computed here
beyond selecting rows; every number shown in the dashboard comes from these saved files. A missing file
raises DashboardDataError so the page can say the result is unavailable instead of inventing a value."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import config
from src.dashboard.data import DashboardDataError

ROOT = config.RESULTS_DIR / "reliability"
SIGNAL, IMAGE = ROOT / "signal", ROOT / "image"
SIGNAL_V1 = ROOT / "signal_v1_predeclared"


def _need(p: Path) -> Path:
    if not p.exists():
        raise DashboardDataError(f"Missing reliability result: {p.relative_to(config.PROJECT_ROOT)} "
                                 "(run python -m src.reliability.signal_experiment / image_experiment)")
    return p


def csv(branch: str, name: str) -> pd.DataFrame:
    return pd.read_csv(_need((SIGNAL if branch == "signal" else IMAGE) / name))


def summary(branch: str) -> dict:
    return json.loads(_need((SIGNAL if branch == "signal" else IMAGE) / "summary.json").read_text(encoding="utf-8"))


def fold_policies() -> list[dict]:
    return json.loads(_need(SIGNAL / "fold_policies.json").read_text(encoding="utf-8"))


def window_reliability() -> pd.DataFrame:
    return pd.read_parquet(_need(SIGNAL / "window_reliability.parquet"))


def v1_policy_results() -> pd.DataFrame | None:
    p = SIGNAL_V1 / "policy_results.csv"
    return pd.read_csv(p) if p.exists() else None


def with_expected_random(sel: pd.DataFrame) -> pd.DataFrame:
    """Show the EXPECTED random order (AURC = risk at full coverage). The saved "random order" rows come from a
    single shuffle, which is a noisy estimate of that value; the saved files are left unchanged."""
    sel, m = sel.copy(), sel.score == "random order"
    for c in [c for c in sel.columns if c == "aurc" or c.startswith("risk_at_")]:
        sel.loc[m, c] = sel.loc[m, "risk_full_coverage"]
    return sel
