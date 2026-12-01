"""Transparent review policy: Inspection Priority Score (IPS) and result states.

Inputs per item (a 2 ms signal window or a weld image)
  u  uncertainty     signal: 1 - max(q, 1 - q) of the calibrated P(bad) q   (0 = certain, 0.5 = coin flip)
                     image : ambiguity mass A = sum over candidate detections of 4 q (1 - q), q = calibrated
                             probability that the detection is correct (0 when every candidate is clearly
                             right or clearly wrong; grows with the number of borderline detections)
  d  novelty         Mahalanobis distance of the input's features (see novelty.py)

Thresholds (all fitted on validation data only)
  tau_u  uncertainty threshold   (a high quantile of u on validation, default 0.90)
  tau_d  novelty threshold       (0.99 quantile of d on held-out in-distribution data)
  tau_r  review threshold on IPS (chosen on validation so the "automated" share is close to the target)

Normalised components     U = u / tau_u,   V = d / tau_d
Inspection Priority Score IPS = 100 * ( w_u * min(1, U) + w_d * min(1, V) ),  w_u + w_d = 1
                          (defaults w_u = 0.6, w_d = 0.4, fixed a priori, NOT tuned on any data)

States (checked in this order)
  1. "Unfamiliar input"   V >= 1           prediction reliability may be reduced
  2. "Uncertain result"   U >= 1           the model's own confidence is low
  3. "Review recommended" IPS >= tau_r
  4. "Automated result — review not currently flagged"

The IPS orders items for human attention. It is NOT a weld-severity score, and no state is a guarantee
of weld quality or safety.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

AUTOMATED = "Automated result — review not currently flagged"
REVIEW = "Review recommended"
UNCERTAIN = "Uncertain result"
UNFAMILIAR = "Unfamiliar input"
STATES = (AUTOMATED, REVIEW, UNCERTAIN, UNFAMILIAR)
STATE_HELP = {
    AUTOMATED: "No reliability flag was raised. This is not a guarantee that the prediction or the weld is correct.",
    REVIEW: "The Inspection Priority Score is above the review threshold: a person should check this result.",
    UNCERTAIN: "The model's calibrated confidence is low for this input; treat the prediction as undecided.",
    UNFAMILIAR: "Unfamiliar input — prediction reliability may be reduced.",
}


@dataclass
class Policy:
    tau_u: float
    tau_d: float
    tau_r: float = 100.0
    w_u: float = 0.6
    w_d: float = 0.4
    target_coverage: float = 0.7

    def __post_init__(self):
        if not (self.tau_u > 0 and self.tau_d > 0):
            raise ValueError("tau_u and tau_d must be positive")
        if not (self.w_u >= 0 and self.w_d >= 0 and abs(self.w_u + self.w_d - 1) < 1e-9):
            raise ValueError("weights must be non-negative and sum to 1")
        if not 0 < self.target_coverage <= 1:
            raise ValueError("target_coverage must be in (0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        return cls(**{k: d[k] for k in ("tau_u", "tau_d", "tau_r", "w_u", "w_d", "target_coverage") if k in d})


def _vec(x, name):
    a = np.asarray(x, dtype=np.float64).ravel()
    if not np.all(np.isfinite(a)) or (a < 0).any():
        raise ValueError(f"{name} must be finite and non-negative")
    return a


def components(u, d, policy: Policy) -> tuple[np.ndarray, np.ndarray]:
    return _vec(u, "uncertainty") / policy.tau_u, _vec(d, "novelty") / policy.tau_d


def ips(u, d, policy: Policy) -> np.ndarray:
    U, V = components(u, d, policy)
    return 100.0 * (policy.w_u * np.minimum(U, 1.0) + policy.w_d * np.minimum(V, 1.0))


def states(u, d, policy: Policy) -> np.ndarray:
    U, V = components(u, d, policy)
    score = 100.0 * (policy.w_u * np.minimum(U, 1.0) + policy.w_d * np.minimum(V, 1.0))
    out = np.full(U.size, AUTOMATED, dtype=object)
    out[score >= policy.tau_r] = REVIEW
    out[U >= 1.0] = UNCERTAIN
    out[V >= 1.0] = UNFAMILIAR
    return out


def decide(u: float, d: float, policy: Policy) -> dict:
    """State and score of ONE item, with the components that produced them."""
    U, V = components([u], [d], policy)
    s = float(ips([u], [d], policy)[0])
    st = str(states([u], [d], policy)[0])
    return {"state": st, "ips": s, "uncertainty": float(u), "novelty": float(d), "U": float(U[0]), "V": float(V[0]),
            "explanation": STATE_HELP[st]}


def fit_review_threshold(u, d, policy: Policy) -> float:
    """Choose tau_r on VALIDATION data: the largest IPS cut whose automated share does not exceed the
    target coverage (items already unfamiliar or uncertain are never automated)."""
    U, V = components(u, d, policy)
    score = 100.0 * (policy.w_u * np.minimum(U, 1.0) + policy.w_d * np.minimum(V, 1.0))
    eligible = (U < 1.0) & (V < 1.0)
    if score.size == 0:
        raise ValueError("no validation items")
    es = np.sort(score[eligible])
    k_max = int(np.floor(policy.target_coverage * score.size + 1e-9))     # automated items allowed
    if es.size <= k_max:
        return 100.0 + 1e-9                           # every eligible item can be automated
    # automated = eligible & (score < t); t = es[k_max] admits at most k_max items, and any larger t
    # would admit es[k_max] as well, so this is the largest admissible cut
    return float(es[k_max])
