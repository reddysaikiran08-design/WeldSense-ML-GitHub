"""Calibration and selective-prediction metrics (pure NumPy, no fitting).

Calibration
  ece(conf, correct)            Expected Calibration Error, equal-width bins:
                                ECE = sum_b (n_b / N) * |acc_b - conf_b|
  reliability_table(...)        per-bin counts, mean confidence and empirical accuracy
  brier(prob, y)                mean (prob - y)^2 for a binary event
  nll(prob, y)                  mean negative log-likelihood of a binary event (probabilities clipped)

Selective prediction
  Each item i carries an error count e_i and an opportunity count n_i (a window: e in {0,1}, n = 1;
  an image: e = FP + FN, n = TP + FP + FN). Items are accepted in ascending order of a review score
  (low score = more trusted). For the accepted set A:
      coverage(A) = |A| / N,      selective risk(A) = sum_{i in A} e_i / sum_{i in A} n_i
  risk_coverage(...) evaluates every distinct score threshold (ties are accepted or rejected together,
  so the curve never depends on an arbitrary tie order). AURC is the mean selective risk over items,
  each item taking the risk at the end of its tie group (Geifman et al.'s AURC, tie-safe).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def _arr(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def _check_prob(p: np.ndarray, name: str) -> None:
    if p.size and (p.min() < 0 or p.max() > 1):
        raise ValueError(f"{name} must lie in [0, 1]")


# --------------------------------------------------------------------------- calibration
def reliability_table(conf, correct, n_bins: int = 15) -> pd.DataFrame:
    """Equal-width bins on [0, 1]; the last bin is closed on the right."""
    c, k = _arr(conf, "conf"), _arr(correct, "correct")
    if c.shape != k.shape:
        raise ValueError("conf and correct must have the same length")
    _check_prob(c, "conf")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": n,
                     "mean_conf": float(c[m].mean()) if n else np.nan,
                     "accuracy": float(k[m].mean()) if n else np.nan})
    return pd.DataFrame(rows)


def ece(conf, correct, n_bins: int = 15) -> float:
    t = reliability_table(conf, correct, n_bins)
    n = t.n.sum()
    if n == 0:
        return float("nan")
    t = t[t.n > 0]
    return float((t.n / n * (t.accuracy - t.mean_conf).abs()).sum())


def max_calibration_error(conf, correct, n_bins: int = 15, min_count: int = 1) -> float:
    t = reliability_table(conf, correct, n_bins)
    t = t[t.n >= min_count]
    return float((t.accuracy - t.mean_conf).abs().max()) if len(t) else float("nan")


def brier(prob, y) -> float:
    p, t = _arr(prob, "prob"), _arr(y, "y")
    _check_prob(p, "prob")
    return float(np.mean((p - t) ** 2)) if p.size else float("nan")


def nll(prob, y) -> float:
    p, t = np.clip(_arr(prob, "prob"), EPS, 1 - EPS), _arr(y, "y")
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))) if p.size else float("nan")


def calibration_summary(prob_event, y_event, n_bins: int = 15) -> dict:
    """Binary event probability -> ECE (on the predicted-class confidence), Brier and NLL."""
    p, y = _arr(prob_event, "prob"), _arr(y_event, "y")
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5) == (y == 1)).astype(float)
    return {"n": int(p.size), "ece": ece(conf, correct, n_bins), "mce": max_calibration_error(conf, correct, n_bins, 20),
            "brier": brier(p, y), "nll": nll(p, y), "accuracy": float(correct.mean()) if p.size else float("nan"),
            "mean_confidence": float(conf.mean()) if p.size else float("nan")}


# --------------------------------------------------------------------------- selective prediction
def risk_coverage(score, errors, opportunities=None) -> pd.DataFrame:
    """Risk-coverage curve. Accept items with score <= threshold, for every distinct threshold."""
    s, e = _arr(score, "score"), _arr(errors, "errors")
    n = np.ones_like(e) if opportunities is None else _arr(opportunities, "opportunities")
    if not (s.shape == e.shape == n.shape):
        raise ValueError("score, errors and opportunities must have the same length")
    if (e < 0).any() or (n < 0).any() or (e > n).any():
        raise ValueError("need 0 <= errors <= opportunities")
    if s.size == 0:
        return pd.DataFrame(columns=["threshold", "accepted", "coverage", "risk"])
    order = np.argsort(s, kind="mergesort")
    s, e, n = s[order], e[order], n[order]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), s.size - 1]          # end of each tie group
    ce, cn = np.cumsum(e)[last], np.cumsum(n)[last]
    risk = np.divide(ce, cn, out=np.zeros_like(ce), where=cn > 0)
    return pd.DataFrame({"threshold": s[last], "accepted": last + 1, "coverage": (last + 1) / s.size, "risk": risk})


def aurc(score, errors, opportunities=None) -> float:
    """Mean selective risk over items (each item takes the risk at the end of its tie group)."""
    rc = risk_coverage(score, errors, opportunities)
    if rc.empty:
        return float("nan")
    sizes = np.diff(np.r_[0, rc.accepted.to_numpy()])
    return float(np.sum(sizes * rc.risk.to_numpy()) / rc.accepted.iloc[-1])


def oracle_aurc(errors, opportunities=None) -> float:
    """AURC of the best possible ordering (ascending per-item error rate)."""
    e = _arr(errors, "errors")
    n = np.ones_like(e) if opportunities is None else _arr(opportunities, "opportunities")
    rate = np.divide(e, n, out=np.zeros_like(e), where=n > 0)
    # break ties so that items with more opportunities and the same rate are accepted first
    key = rate - 1e-12 * n
    return aurc(np.argsort(np.argsort(key, kind="mergesort"), kind="mergesort"), e, n)


def total_risk(errors, opportunities=None) -> float:
    e = _arr(errors, "errors")
    n = np.ones_like(e) if opportunities is None else _arr(opportunities, "opportunities")
    return float(e.sum() / n.sum()) if n.sum() > 0 else float("nan")


def risk_at_coverage(score, errors, opportunities=None, coverage: float = 0.8) -> dict:
    """Largest tie-safe acceptance set whose coverage does not exceed `coverage`."""
    rc = risk_coverage(score, errors, opportunities)
    ok = rc[rc.coverage <= coverage + 1e-12]
    if ok.empty:
        return {"coverage": 0.0, "risk": float("nan"), "threshold": float("nan")}
    r = ok.iloc[-1]
    return {"coverage": float(r.coverage), "risk": float(r.risk), "threshold": float(r.threshold)}


def selective_summary(accept_mask, errors, opportunities=None) -> dict:
    """Coverage and risk of an explicit accept/flag decision (e.g. a policy's automated state)."""
    a = np.asarray(accept_mask, dtype=bool).ravel()
    e = _arr(errors, "errors")
    n = np.ones_like(e) if opportunities is None else _arr(opportunities, "opportunities")
    if not (a.shape == e.shape == n.shape):
        raise ValueError("lengths differ")

    def r(m):
        return float(e[m].sum() / n[m].sum()) if n[m].sum() > 0 else float("nan")
    return {"n": int(a.size), "accepted": int(a.sum()), "coverage": float(a.mean()) if a.size else float("nan"),
            "risk_all": r(np.ones_like(a)), "risk_accepted": r(a), "risk_flagged": r(~a)}


def balanced_accuracy(y_true, y_pred) -> float:
    """Mean per-class recall over the classes present (nan if empty)."""
    t, p = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    if t.size == 0:
        return float("nan")
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))


def auroc(score_pos, score_neg) -> float:
    """P(score of a positive > score of a negative) + 0.5 P(tie) (Mann-Whitney)."""
    a, b = _arr(score_pos, "pos"), _arr(score_neg, "neg")
    if a.size == 0 or b.size == 0:
        return float("nan")
    allv = np.r_[a, b]
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    return float((ranks[:a.size].sum() - a.size * (a.size + 1) / 2) / (a.size * b.size))
