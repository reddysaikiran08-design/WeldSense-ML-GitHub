"""Advanced waveform-shape and current-voltage features for 200-sample welding windows.

All functions take 2-D arrays (rows = windows, columns = samples) and return one value per row.
They are pure NumPy/SciPy and never return NaN/inf for finite input: every division has a
documented fallback. `assert_finite` is provided so callers can refuse non-finite features.

Sampling: official rate fs = 100 kHz -> a 200-sample window lasts 2 ms.
FFT resolution: an N-point FFT has bin spacing fs / N = 100,000 / 200 = 500 Hz, and the
one-sided spectrum (rfft) has N/2 + 1 = 101 bins at 0, 500, 1000, ..., 50,000 Hz (Nyquist).
Consequences: (1) nothing below 500 Hz can be resolved except as DC; any slower process (e.g. a
pulse frequency of a few hundred Hz, or drift) appears as DC / leakage into the first bins;
(2) dominant frequency and centroid are quantised/limited by that 500 Hz grid;
(3) no window function is applied, so energy of components not exactly on a bin leaks into
neighbouring bins (spectral leakage).

Feature families (per channel: current and voltage) — 13 per channel, 26 total
---------------------------------------------------------------------------------
A. Time domain (7)
   mean_abs_diff1     mean |x[t+1] - x[t]|
   std_diff1          population std of first differences
   mean_abs_diff2     mean |x[t+2] - 2x[t+1] + x[t]|
   max_abs_diff1      max |x[t+1] - x[t]|
   crest_factor       max|x| / RMS(x) on the RAW signal (incl. DC). RMS ~ 0 -> 0.
   zero_crossing_rate after centring c = x - mean(x): count of t with c[t]*c[t+1] < 0,
                      divided by (N-1). Exact zeros do not count as crossings. Constant -> 0.
   peak_count         number of local maxima found by scipy.signal.find_peaks with
                      prominence >= 10% of the window's peak-to-peak range. Windows whose
                      range is ~0 have 0 peaks. Plateaus count once (SciPy behaviour).
B. Frequency domain (6) — computed on the centred signal (DC removed), one-sided power
   spectrum P_k = |rfft(c)_k|^2, interior bins doubled (two-sided power), DC bin excluded.
   dominant_freq_hz   frequency of the largest P_k (k >= 1)
   spectral_centroid_hz  sum(f_k P_k) / sum(P_k)
   spectral_entropy   Shannon entropy of P_k / sum(P_k), normalised by log2(#bins) -> [0, 1]
   power_ratio_low    share of power in (0, 5 kHz]      -> bins 500 Hz .. 5 kHz   (10 bins)
   power_ratio_mid    share of power in (5, 20 kHz]     -> bins 5.5 .. 20 kHz     (30 bins)
   power_ratio_high   share of power in (20, 50 kHz]    -> bins 20.5 .. 50 kHz    (60 bins)
   Band boundaries are fixed engineering choices (not tuned on data). If the window has
   (near-)zero variance, all six are set to 0.

C. Current-voltage relationship (6)
   iv_corr            Pearson correlation of I and V (0 if either std ~ 0)
   iv_cov             population covariance of I and V (units A*V)
   iv_diff_corr       Pearson correlation of first differences dI, dV (0 if either std ~ 0)
   vi_ratio_mean      mean of V/I over samples with I >= 5 A (apparent arc resistance, ohm)
   vi_ratio_std       population std of the same ratios
   vi_ratio_valid_fraction  fraction of samples with I >= 5 A
   Safe division rule: V/I is only evaluated where I >= I_MIN_FOR_RATIO = 5 A. Below that the
   arc is effectively off / near zero current and V/I explodes or changes sign (small negative
   currents occur in this dataset as sensor offset). If no sample qualifies, ratio mean/std are
   set to 0 and vi_ratio_valid_fraction = 0 flags it.

Limitations (documented, not hidden)
   * These are generic signal descriptors; not all are physically meaningful for welding.
     V/I is only an "apparent resistance" and includes cable/contact drops; correlation sign
     depends on the power source control mode.
   * The 0 fallbacks are conventions; a value of 0 can also occur naturally.
   * 2 ms windows are short: features capture sub-millisecond shape, not run-level trends.
   * Peak count depends on the 10% prominence rule; it is not a physical droplet count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from src import config

FS = config.REAL_SAMPLE_RATE_HZ
I_MIN_FOR_RATIO = 5.0                  # amps
PEAK_PROMINENCE_FRACTION = 0.10        # of the window's peak-to-peak range
BANDS_HZ = {"low": (0.0, 5_000.0), "mid": (5_000.0, 20_000.0), "high": (20_000.0, 50_000.0)}  # (lo, hi]
REL_TOL = 1e-9                         # "zero variance" tolerance relative to signal magnitude

TIME_FEATURES = ("mean_abs_diff1", "std_diff1", "mean_abs_diff2", "max_abs_diff1",
                 "crest_factor", "zero_crossing_rate", "peak_count")
FREQ_FEATURES = ("dominant_freq_hz", "spectral_centroid_hz", "spectral_entropy",
                 "power_ratio_low", "power_ratio_mid", "power_ratio_high")
CROSS_FEATURES = ("iv_corr", "iv_cov", "iv_diff_corr", "vi_ratio_mean", "vi_ratio_std",
                  "vi_ratio_valid_fraction")
ADVANCED_FEATURE_COLUMNS = (
    [f"{ch}_{f}" for ch in ("current", "voltage") for f in TIME_FEATURES + FREQ_FEATURES]
    + list(CROSS_FEATURES)
)


def _as2d(x) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[1] < 3:
        raise ValueError("need at least 3 samples per window")
    return x


def _nonconstant(x: np.ndarray) -> np.ndarray:
    """True where the row has non-negligible variance."""
    scale = np.maximum(1.0, np.abs(x).max(axis=1))
    return x.std(axis=1) > REL_TOL * scale


def _safe_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac, bc = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    cov = (ac * bc).mean(axis=1)
    sa, sb = a.std(axis=1), b.std(axis=1)
    ok = _nonconstant(a) & _nonconstant(b)
    out = np.zeros(len(a))
    out[ok] = cov[ok] / (sa[ok] * sb[ok])
    return np.clip(out, -1.0, 1.0)


# --------------------------------------------------------------------------- A. time domain
def peak_count(x) -> np.ndarray:
    x = _as2d(x)
    ptp = np.ptp(x, axis=1)
    ok = _nonconstant(x)
    out = np.zeros(len(x))
    for i in np.flatnonzero(ok):
        peaks, _ = find_peaks(x[i], prominence=PEAK_PROMINENCE_FRACTION * ptp[i])
        out[i] = len(peaks)
    return out


def time_domain_features(x) -> dict[str, np.ndarray]:
    x = _as2d(x)
    n = x.shape[1]
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    rms = np.sqrt(np.mean(x * x, axis=1))
    peak = np.abs(x).max(axis=1)
    crest = np.zeros(len(x))
    ok = rms > REL_TOL * np.maximum(1.0, peak)
    crest[ok] = peak[ok] / rms[ok]
    c = x - x.mean(axis=1, keepdims=True)
    zc = np.where(_nonconstant(x), (c[:, :-1] * c[:, 1:] < 0).sum(axis=1) / (n - 1), 0.0)
    return {
        "mean_abs_diff1": np.abs(d1).mean(axis=1),
        "std_diff1": d1.std(axis=1),
        "mean_abs_diff2": np.abs(d2).mean(axis=1),
        "max_abs_diff1": np.abs(d1).max(axis=1),
        "crest_factor": crest,
        "zero_crossing_rate": zc,
        "peak_count": peak_count(x),
    }


# --------------------------------------------------------------------------- B. frequency domain
def power_spectrum(x, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    """One-sided power spectrum of the centred signal, DC excluded. Returns (freqs, power)."""
    x = _as2d(x)
    n = x.shape[1]
    c = x - x.mean(axis=1, keepdims=True)
    p = np.abs(np.fft.rfft(c, axis=1)) ** 2
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    last = p.shape[1] - 1 if n % 2 == 0 else p.shape[1]   # Nyquist bin (even n) is not doubled
    p[:, 1:last] *= 2.0
    return f[1:], p[:, 1:]


def frequency_features(x, fs: float = FS) -> dict[str, np.ndarray]:
    x = _as2d(x)
    f, p = power_spectrum(x, fs)
    total = p.sum(axis=1)
    ok = _nonconstant(x) & (total > 0)
    out = {k: np.zeros(len(x)) for k in FREQ_FEATURES}
    if ok.any():
        po = p[ok] / total[ok, None]
        out["dominant_freq_hz"][ok] = f[np.argmax(p[ok], axis=1)]
        out["spectral_centroid_hz"][ok] = (po * f).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.where(po > 0, po * np.log2(po), 0.0).sum(axis=1)
        out["spectral_entropy"][ok] = np.clip(ent / np.log2(len(f)), 0.0, 1.0)
        for band, (lo, hi) in BANDS_HZ.items():
            m = (f > lo) & (f <= hi)
            out[f"power_ratio_{band}"][ok] = po[:, m].sum(axis=1)
    return out


# --------------------------------------------------------------------------- C. current-voltage
def cross_features(current, voltage) -> dict[str, np.ndarray]:
    i, v = _as2d(current), _as2d(voltage)
    if i.shape != v.shape:
        raise ValueError(f"current {i.shape} and voltage {v.shape} differ")
    n = i.shape[1]
    ic, vc = i - i.mean(axis=1, keepdims=True), v - v.mean(axis=1, keepdims=True)
    valid = i >= I_MIN_FOR_RATIO
    cnt = valid.sum(axis=1)
    ratio = np.divide(v, i, out=np.zeros_like(v), where=valid)
    mean_r = np.divide(ratio.sum(axis=1), cnt, out=np.zeros(len(i)), where=cnt > 0)
    dev = np.where(valid, ratio - mean_r[:, None], 0.0)
    std_r = np.sqrt(np.divide((dev * dev).sum(axis=1), cnt, out=np.zeros(len(i)), where=cnt > 0))
    return {
        "iv_corr": _safe_corr(i, v),
        "iv_cov": (ic * vc).mean(axis=1),
        "iv_diff_corr": _safe_corr(np.diff(i, axis=1), np.diff(v, axis=1)),
        "vi_ratio_mean": mean_r,
        "vi_ratio_std": std_r,
        "vi_ratio_valid_fraction": cnt / n,
    }


# --------------------------------------------------------------------------- all
def compute_advanced_features(current, voltage, fs: float = FS) -> pd.DataFrame:
    i, v = _as2d(current), _as2d(voltage)
    out = {}
    for ch, x in (("current", i), ("voltage", v)):
        for k, val in {**time_domain_features(x), **frequency_features(x, fs)}.items():
            out[f"{ch}_{k}"] = val
    out.update(cross_features(i, v))
    return pd.DataFrame(out, columns=ADVANCED_FEATURE_COLUMNS)


def nonfinite_rows(features: pd.DataFrame) -> np.ndarray:
    return ~np.isfinite(features.to_numpy(dtype=np.float64)).all(axis=1)


def assert_finite(features: pd.DataFrame, what: str = "features") -> None:
    bad = nonfinite_rows(features)
    if bad.any():
        cols = features.columns[~np.isfinite(features.to_numpy(dtype=np.float64)).all(axis=0)].tolist()
        raise ValueError(f"{int(bad.sum())} rows of {what} contain NaN/inf (columns: {cols})")
