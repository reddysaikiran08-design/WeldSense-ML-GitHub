"""Signal feature extraction for welding current/voltage waveforms.

Per signal: mean, std, RMS, min, max, peak-to-peak, energy.
Energy is the discrete signal energy sum(x^2) * dt (units A^2*s or V^2*s), so it
does not depend on the sampling rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

FEATURE_NAMES = ("mean", "std", "rms", "min", "max", "peak_to_peak", "energy")
CHANNELS = ("current", "voltage")


def signal_features(x: np.ndarray, sample_rate: float = config.SAMPLE_RATE_HZ) -> np.ndarray:
    """Compute features along the last axis. Works for 1-D (one signal) or 2-D (many signals)."""
    x = np.asarray(x, dtype=float)
    mn = x.min(axis=-1)
    mx = x.max(axis=-1)
    return np.stack(
        [
            x.mean(axis=-1),
            x.std(axis=-1),
            np.sqrt(np.mean(x**2, axis=-1)),
            mn,
            mx,
            mx - mn,
            np.sum(x**2, axis=-1) / sample_rate,
        ],
        axis=-1,
    )


def feature_columns() -> list[str]:
    return [f"{ch}_{name}" for ch in CHANNELS for name in FEATURE_NAMES]


def extract_features(
    current: np.ndarray, voltage: np.ndarray, sample_rate: float = config.SAMPLE_RATE_HZ
) -> pd.DataFrame:
    """Return a feature table (one row per weld). Accepts single waveforms or 2-D batches."""
    cur = np.atleast_2d(current)
    vol = np.atleast_2d(voltage)
    if cur.shape != vol.shape:
        raise ValueError(f"current {cur.shape} and voltage {vol.shape} shapes differ")
    feats = np.hstack([signal_features(cur, sample_rate), signal_features(vol, sample_rate)])
    return pd.DataFrame(feats, columns=feature_columns())
