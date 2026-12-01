"""Feature-space novelty ("unfamiliar input") scores.

MahalanobisNovelty (used by both branches)
  Features are standardised with the reference mean mu and standard deviation s; the covariance of the
  standardised reference features is estimated with Ledoit-Wolf shrinkage (well-conditioned even with
  512-d image embeddings and ~2,000 reference images). For an input x with standardised value
  x' = (x - mu) / s the novelty score is the Mahalanobis distance

      d(x) = sqrt( (x' - m)^T  Sigma^-1  (x' - m) )      (m = mean of the standardised reference = 0)

  An input is flagged as unfamiliar when d(x) >= tau, where tau is a high quantile (default 0.99) of
  d on HELD-OUT in-distribution data (never the reference itself, whose distances are biased low).
  By construction about 1 % of comparable in-distribution inputs are flagged.

KNNNovelty (comparison baseline for the image branch)
  Mean cosine distance to the k nearest reference embeddings.

Neither score detects every kind of distribution shift: they measure distance from the reference
features only, and an unusual input can still look familiar in feature space.
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf


def _matrix(X, name: str = "X") -> np.ndarray:
    a = np.asarray(X, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-D")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


class MahalanobisNovelty:
    def __init__(self, quantile: float = 0.99):
        if not 0 < quantile < 1:
            raise ValueError("quantile must be in (0, 1)")
        self.quantile = quantile
        self.mean_ = self.scale_ = self.precision_ = None
        self.shrinkage_ = None
        self.threshold_ = None

    def fit(self, X) -> "MahalanobisNovelty":
        X = _matrix(X)
        if X.shape[0] < 3:
            raise ValueError("need at least 3 reference samples")
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 1e-12, sd, 1.0)                 # constant features contribute nothing
        Z = (X - self.mean_) / self.scale_
        lw = LedoitWolf(assume_centered=True).fit(Z)
        self.precision_ = lw.precision_
        self.shrinkage_ = float(lw.shrinkage_)
        return self

    def score(self, X) -> np.ndarray:
        if self.precision_ is None:
            raise RuntimeError("novelty model is not fitted")
        X = _matrix(X)
        if X.shape[1] != self.mean_.size:
            raise ValueError(f"expected {self.mean_.size} features, got {X.shape[1]}")
        Z = (X - self.mean_) / self.scale_
        d2 = np.einsum("ij,jk,ik->i", Z, self.precision_, Z)
        return np.sqrt(np.clip(d2, 0, None))

    def set_threshold(self, heldout_scores) -> float:
        s = np.asarray(heldout_scores, dtype=np.float64).ravel()
        if s.size == 0:
            raise ValueError("need held-out in-distribution scores to set the threshold")
        self.threshold_ = float(np.quantile(s, self.quantile))
        return self.threshold_

    def flag(self, X) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("threshold not set")
        return self.score(X) >= self.threshold_

    def to_dict(self) -> dict:
        return {"quantile": self.quantile, "mean": self.mean_, "scale": self.scale_, "precision": self.precision_,
                "shrinkage": self.shrinkage_, "threshold": self.threshold_}

    @classmethod
    def from_dict(cls, d: dict) -> "MahalanobisNovelty":
        m = cls(d["quantile"])
        m.mean_, m.scale_, m.precision_ = (np.asarray(d[k], dtype=np.float64) for k in ("mean", "scale", "precision"))
        m.shrinkage_, m.threshold_ = d.get("shrinkage"), d.get("threshold")
        return m


class KNNNovelty:
    """Mean cosine distance to the k nearest reference rows (brute force; fine for a few thousand rows)."""

    def __init__(self, k: int = 5):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.ref_ = None

    @staticmethod
    def _unit(X):
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(n > 1e-12, n, 1.0)

    def fit(self, X) -> "KNNNovelty":
        X = _matrix(X)
        if X.shape[0] < self.k:
            raise ValueError("fewer reference rows than k")
        self.ref_ = self._unit(X)
        return self

    def score(self, X, exclude_self: bool = False) -> np.ndarray:
        if self.ref_ is None:
            raise RuntimeError("novelty model is not fitted")
        Q = self._unit(_matrix(X))
        out = np.empty(Q.shape[0])
        for i in range(0, Q.shape[0], 512):
            d = 1 - Q[i:i + 512] @ self.ref_.T
            k = self.k + int(exclude_self)
            part = np.sort(np.partition(d, k - 1, axis=1)[:, :k], axis=1)
            out[i:i + 512] = part[:, int(exclude_self):].mean(axis=1)
        return out
