"""Static figures for the reliability report (results/reliability/figures/*.png).

Reads only the saved CSV/JSON results of signal_experiment and image_experiment; computes nothing new.
Usage:  python -m src.reliability.report
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

REL = config.RESULTS_DIR / "reliability"
FIG = REL / "figures"
C = ["#2a78d6", "#eb6834", "#1baf7a"]           # palette slots 1-3 (light surface)
REF = "#898781"


def _ax(title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


def reliability(bins: pd.DataFrame, title: str, path, min_count: int = 20) -> None:
    fig, ax = _ax(title, "Mean predicted confidence in bin", "Observed accuracy in bin")
    ax.plot([0, 1], [0, 1], "--", color=REF, linewidth=1, label="Perfect calibration")
    for i, (name, t) in enumerate(bins.groupby("method", sort=False)):
        t = t[t.n >= min_count]
        ax.plot(t.mean_conf, t.accuracy, "-o", color=C[i], markersize=4, linewidth=1.8, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def coverage_risk(curves: pd.DataFrame, order: list[str], title: str, ylabel: str, path) -> None:
    fig, ax = _ax(title, "Coverage (share accepted without review)", ylabel)
    for i, name in enumerate(order):
        c = curves[curves.score == name].sort_values("coverage")
        ax.plot(c.coverage, c.risk, color=C[i], linewidth=1.8, label=name)
    r = curves[curves.score == "random order"].sort_values("coverage")
    ax.plot(r.coverage, r.risk, "--", color=REF, linewidth=1.2, label="random order (one shuffle)")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    img, sig = REL / "image", REL / "signal"
    if (img / "reliability_bins.csv").exists():
        b = pd.read_csv(img / "reliability_bins.csv")
        reliability(b[b.split == "test"], "Image: detection reliability (test candidates)", FIG / "image_reliability_diagram.png")
        cur = pd.read_csv(img / "risk_coverage_curves.csv")
        src = pd.read_json(img / "summary.json", typ="series")["uncertainty_source"]
        amb = "ambiguity mass (calibrated)" if src == "calibrated" else "ambiguity mass (raw confidence)"
        coverage_risk(cur[cur.split == "test"], [amb, "detection count (>= 0.25)", "inspection priority score"],
                      "Image: coverage vs detection error (test)", "(FP + FN) / (TP + FP + FN) among accepted",
                      FIG / "image_coverage_risk.png")
        h = pd.read_csv(img / "confidence_distribution.csv")
        h = h[h.split == "test"]
        fig, ax = _ax("Image: calibrated confidence, correct vs incorrect (test)", "Calibrated confidence", "Detections")
        for i, (lab, name) in enumerate([(1, "correct"), (0, "incorrect")]):
            ax.hist(h.loc[h.correct == lab, "calibrated"], bins=20, range=(0, 1), alpha=0.7, color=C[i], label=name)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "image_confidence_distribution.png")
        plt.close(fig)
        p = pd.read_csv(img / "novelty_proxy_results.csv")
        p = p[~p.variant.str.startswith("validation")]
        fig, ax = _ax("Image: share flagged 'Unfamiliar input' (proxy corruptions)", "", "Share flagged")
        ax.bar(p.variant, p.flag_rate_mahalanobis, color=C[0])
        ax.axhline(0.01, linestyle="--", color=REF, linewidth=1, label="design rate 1 %")
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "image_novelty_proxy.png")
        plt.close(fig)
    if (sig / "reliability_bins.csv").exists():
        reliability(pd.read_csv(sig / "reliability_bins.csv"), "Signal: decision reliability (held-out experiments)",
                    FIG / "signal_reliability_diagram.png", 200)
        coverage_risk(pd.read_csv(sig / "risk_coverage_curves.csv"),
                      ["uncertainty (raw confidence)", "novelty", "inspection priority score"],
                      "Signal: coverage vs error (held-out experiments, pooled)", "Error rate among accepted",
                      FIG / "signal_coverage_risk.png")
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
