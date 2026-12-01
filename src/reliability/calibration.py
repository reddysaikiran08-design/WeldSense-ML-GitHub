"""Post-hoc probability calibration for a binary event ("this prediction is correct" / "window is bad").

All calibrators map an input probability p (and optionally a class id) to a calibrated q. They work on
the logit z = log(p / (1 - p)) with p clipped to [1e-6, 1 - 1e-6]:

  identity        q = p
  temperature     q = sigmoid(z / T)                    1 parameter, T > 0 (ordering preserved)
  platt           q = sigmoid(a z + b)                  2 parameters (ordering preserved when a > 0)
  platt_per_class q = sigmoid(a_c z + b_c)              2 per class; classes with too few samples or a
                                                        single outcome fall back to the global Platt map
  isotonic        q = isotonic regression of y on p     non-parametric, monotone non-decreasing

Parameters are fitted by minimising the negative log-likelihood (L-BFGS-B, deterministic). Fitting is
always done on validation data by the experiment scripts; nothing here sees test data.
`select_calibrator` chooses a method by grouped cross-validation NLL on the fitting data only.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from src.reliability import metrics as rm

EPS = 1e-6
METHODS = ("identity", "temperature", "platt", "platt_per_class", "isotonic")
MIN_PER_CLASS = 50


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def _check(p, y=None):
    p = np.asarray(p, dtype=np.float64).ravel()
    if not np.all(np.isfinite(p)) or (p.size and (p.min() < 0 or p.max() > 1)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if y is None:
        return p
    y = np.asarray(y, dtype=np.float64).ravel()
    if y.shape != p.shape:
        raise ValueError("p and y must have the same length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must be binary (0/1)")
    return p, y


def _fit_affine(z, y, slope: bool = True) -> tuple[float, float]:
    """Minimise NLL of sigmoid(a z + b) (slope=True) or sigmoid(z / T) (slope=False -> returns (1/T, 0))."""
    if slope:
        def f(w):
            s = w[0] * z + w[1]
            return np.mean(np.logaddexp(0, s) - y * s)
        r = minimize(f, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
        return float(r.x[0]), float(r.x[1])

    def g(w):
        s = z * np.exp(-w[0])                          # T = exp(w) > 0
        return np.mean(np.logaddexp(0, s) - y * s)
    r = minimize(g, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(np.log(0.05), np.log(50.0))])
    return float(np.exp(-r.x[0])), 0.0


class Calibrator:
    """Fitted calibration map. Serialisable with to_dict / from_dict (JSON-safe)."""

    def __init__(self, method: str = "identity"):
        if method not in METHODS:
            raise ValueError(f"unknown calibration method {method!r}; choose from {METHODS}")
        self.method = method
        self.params: dict = {}
        self.fitted = method == "identity"

    # ---------------------------------------------------------------- fit / predict
    def fit(self, p, y, cls=None) -> "Calibrator":
        p, y = _check(p, y)
        if p.size == 0:
            raise ValueError("cannot fit a calibrator on an empty set")
        z = logit(p)
        m = self.method
        if m == "temperature":
            inv_t, _ = _fit_affine(z, y, slope=False)
            self.params = {"T": 1.0 / inv_t}
        elif m == "platt":
            a, b = _fit_affine(z, y)
            self.params = {"a": a, "b": b}
        elif m == "platt_per_class":
            if cls is None:
                raise ValueError("platt_per_class needs class ids")
            c = np.asarray(cls).ravel()
            ga, gb = _fit_affine(z, y)
            per = {}
            for k in np.unique(c):
                mk = c == k
                if mk.sum() >= MIN_PER_CLASS and 0 < y[mk].mean() < 1:
                    a, b = _fit_affine(z[mk], y[mk])
                    per[str(int(k))] = {"a": a, "b": b, "n": int(mk.sum())}
            self.params = {"global": {"a": ga, "b": gb}, "per_class": per}
        elif m == "isotonic":
            iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip", increasing=True).fit(p, y)
            self.params = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
        self.fitted = True
        return self

    def predict(self, p, cls=None) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("calibrator is not fitted")
        p = _check(p)
        if p.size == 0:
            return p.copy()
        z = logit(p)
        m = self.method
        if m == "identity":
            return p.copy()
        if m == "temperature":
            return sigmoid(z / self.params["T"])
        if m == "platt":
            return sigmoid(self.params["a"] * z + self.params["b"])
        if m == "platt_per_class":
            if cls is None:
                raise ValueError("platt_per_class needs class ids")
            c = np.asarray(cls).ravel()
            g = self.params["global"]
            a = np.full(p.size, g["a"])
            b = np.full(p.size, g["b"])
            for k, v in self.params["per_class"].items():
                mk = c == int(k)
                a[mk], b[mk] = v["a"], v["b"]
            return sigmoid(a * z + b)
        x, yv = np.asarray(self.params["x"]), np.asarray(self.params["y"])
        return np.clip(np.interp(p, x, yv), EPS, 1 - EPS)

    # ---------------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return {"method": self.method, "params": self.params}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        c = cls(d["method"])
        c.params = d.get("params", {})
        c.fitted = True
        return c


def select_calibrator(p, y, groups, cls=None, methods=METHODS, n_splits: int = 5) -> tuple[str, list[dict]]:
    """Grouped K-fold cross-validated NLL / ECE of each method on the FITTING data only.

    Returns (best method by mean CV NLL, per-method rows). Groups keep correlated items (all boxes of an
    image, all windows of an experiment) in the same fold.
    """
    p, y = _check(p, y)
    g = np.asarray(groups).ravel()
    k = min(n_splits, len(np.unique(g)))
    if k < 2:
        raise ValueError("need at least two groups for cross-validation")
    c = None if cls is None else np.asarray(cls).ravel()
    rows = []
    for m in methods:
        if m == "platt_per_class" and c is None:
            continue
        out = np.empty_like(p)
        for tr, te in GroupKFold(n_splits=k).split(p, y, g):
            cal = Calibrator(m).fit(p[tr], y[tr], None if c is None else c[tr])
            out[te] = cal.predict(p[te], None if c is None else c[te])
        rows.append({"method": m, "cv_nll": rm.nll(out, y), "cv_brier": rm.brier(out, y),
                     "cv_ece_event": rm.ece(out, y)})
    best = min(rows, key=lambda r: r["cv_nll"])["method"]
    return best, rows
