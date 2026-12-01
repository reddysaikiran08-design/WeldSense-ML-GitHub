"""Synthetic welding waveform generator.

*** SYNTHETIC DATA ONLY ***
This module simulates arc-welding current/voltage recordings so the pipeline can be
built and tested before the real dataset is available. The physics is deliberately
simplified; models trained on this data say nothing about real-world performance.

Good welds: stable current/voltage with inverter ripple, sensor noise and the
occasional brief short circuit (normal in short-arc transfer).
Bad welds: one of several simulated defect mechanisms with random severity:
  - arc_instability : heavy, erratic fluctuation in both signals
  - short_circuit   : repeated voltage collapses with current spikes
  - wire_feed_drift : slow drift of current/voltage across the weld
  - arc_outage      : arc extinguishes briefly (current ~0, voltage jumps to open-circuit)
A small fraction of labels is flipped to mimic imperfect quality inspection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import config

DEFECT_TYPES = ("arc_instability", "short_circuit", "wire_feed_drift", "arc_outage")


def time_axis(sample_rate: int = config.SAMPLE_RATE_HZ, duration: float = config.DURATION_S) -> np.ndarray:
    n = int(round(sample_rate * duration))
    return np.arange(n) / sample_rate


def _base_signals(rng: np.random.Generator, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stable arc: nominal level + inverter ripple + sensor noise."""
    n = t.size
    i_nom = rng.normal(160.0, 12.0)            # amps
    v_nom = rng.normal(24.0, 1.5)              # volts
    ripple_f = rng.uniform(80.0, 120.0)        # Hz
    phase = rng.uniform(0, 2 * np.pi)
    ripple_i = rng.uniform(2.0, 5.0)
    ripple = np.sin(2 * np.pi * ripple_f * t + phase)

    current = i_nom + ripple_i * ripple + rng.normal(0, rng.uniform(2.0, 5.0), n)
    voltage = v_nom + 0.15 * ripple_i * ripple + rng.normal(0, rng.uniform(0.3, 0.8), n)
    return current, voltage


def _add_short_circuits(rng, current, voltage, sample_rate, n_events, spike_amp):
    n = current.size
    for _ in range(n_events):
        width = int(rng.uniform(0.002, 0.006) * sample_rate)
        start = rng.integers(0, max(1, n - width))
        sl = slice(start, start + width)
        voltage[sl] = rng.uniform(2.0, 5.0) + rng.normal(0, 0.3, width)
        current[sl] += spike_amp * rng.uniform(0.6, 1.0)


def _apply_defect(rng, defect, severity, t, current, voltage, sample_rate):
    n = t.size
    if defect == "arc_instability":
        current += rng.normal(0, 4 + 20 * severity, n)
        voltage += rng.normal(0, 0.5 + 3 * severity, n)
    elif defect == "short_circuit":
        _add_short_circuits(rng, current, voltage, sample_rate,
                            n_events=1 + int(8 * severity), spike_amp=50 + 150 * severity)
    elif defect == "wire_feed_drift":
        ramp = t / t[-1] - 0.5
        sign = rng.choice([-1.0, 1.0])
        current += sign * 60 * severity * ramp
        voltage -= sign * 6 * severity * ramp
    elif defect == "arc_outage":
        for _ in range(rng.integers(1, 3)):
            width = int(rng.uniform(0.005, 0.005 + 0.02 * severity) * sample_rate)
            start = rng.integers(0, max(1, n - width))
            sl = slice(start, start + width)
            current[sl] = rng.uniform(0, 8, width)
            voltage[sl] = rng.uniform(50, 60) + rng.normal(0, 1.0, width)
    else:
        raise ValueError(f"Unknown defect type: {defect}")


def generate_weld(
    rng: np.random.Generator,
    quality: str = "Good",
    defect: str | None = None,
    severity: float | None = None,
    sample_rate: int = config.SAMPLE_RATE_HZ,
    duration: float = config.DURATION_S,
) -> dict:
    """Generate one synthetic weld. Returns dict with current, voltage, defect, severity."""
    t = time_axis(sample_rate, duration)
    current, voltage = _base_signals(rng, t)

    if quality == "Good":
        # Occasional brief short circuits are normal and create overlap with Bad welds.
        n_events = rng.poisson(0.7)
        if n_events:
            _add_short_circuits(rng, current, voltage, sample_rate, n_events, spike_amp=rng.uniform(20, 60))
        defect, severity = "none", 0.0
    elif quality == "Bad":
        defect = defect or rng.choice(DEFECT_TYPES)
        severity = float(rng.uniform(0.15, 1.0) if severity is None else severity)
        _apply_defect(rng, defect, severity, t, current, voltage, sample_rate)
    else:
        raise ValueError("quality must be 'Good' or 'Bad'")

    return {
        "current": np.clip(current, 0, None),
        "voltage": np.clip(voltage, 0, None),
        "defect": str(defect),
        "severity": float(severity),
    }


def generate_dataset(
    n_welds: int = config.N_WELDS,
    good_fraction: float = config.GOOD_FRACTION,
    label_noise: float = config.LABEL_NOISE,
    seed: int = config.RANDOM_SEED,
    sample_rate: int = config.SAMPLE_RATE_HZ,
    duration: float = config.DURATION_S,
) -> dict:
    """Generate a full synthetic dataset. Labels: 0 = Good, 1 = Bad."""
    rng = np.random.default_rng(seed)
    n_good = int(round(n_welds * good_fraction))
    qualities = np.array(["Good"] * n_good + ["Bad"] * (n_welds - n_good))
    rng.shuffle(qualities)

    welds = [generate_weld(rng, q, sample_rate=sample_rate, duration=duration) for q in qualities]
    true_labels = (qualities == "Bad").astype(int)

    labels = true_labels.copy()
    flip = rng.random(n_welds) < label_noise
    labels[flip] = 1 - labels[flip]

    return {
        "time": time_axis(sample_rate, duration),
        "current": np.stack([w["current"] for w in welds]),
        "voltage": np.stack([w["voltage"] for w in welds]),
        "label": labels,
        "true_label": true_labels,
        "label_flipped": flip,
        "defect": np.array([w["defect"] for w in welds]),
        "severity": np.array([w["severity"] for w in welds]),
        "sample_rate": np.array(sample_rate),
        "is_synthetic": np.array(True),
    }


def save_dataset(dataset: dict, path: Path = config.SYNTHETIC_DATASET_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dataset)
    return path


def load_dataset(path: Path = config.SYNTHETIC_DATASET_PATH) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


if __name__ == "__main__":
    ds = generate_dataset()
    out = save_dataset(ds)
    print(f"[SYNTHETIC] Saved {len(ds['label'])} welds to {out}")
