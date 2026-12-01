"""Semi-supervised learning (self-training) vs supervised Logistic Regression on REAL data.

Method
  * Base model: exactly the baseline Logistic Regression pipeline from src.evaluation.build_models
    (StandardScaler + LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)).
  * Semi-supervised: sklearn.semi_supervised.SelfTrainingClassifier(estimator=<that pipeline>,
    criterion="threshold", threshold=0.90, max_iter=10). sklearn marks unlabelled samples with -1,
    which matches this dataset's encoding. Pseudo-labels are produced only by the model's own
    predicted probabilities on TRAINING-experiment unlabelled windows; none are invented.
  * Features: the single-window 46-feature set (original 14 + 32 advanced). The primary reference
    is the saved single-window baseline (results/real_data_advanced_features: LR pooled balanced
    accuracy 0.7148), which the 100% supervised arm must reproduce.

Protocol (per Leave-One-Experiment-Out fold, same folds as all previous stages)
  * Labelled pool: labelled (0/1) windows of the three training experiments.
  * Labelled fraction f in {10, 25, 50, 100}%: stratified sample of that pool (fixed seed);
    the same subset is used by the supervised and the semi-supervised model.
  * Unlabelled pool: ONLY windows labelled -1 in the three training experiments. Labelled
    windows left out of the subset are NOT recycled as unlabelled (keeps the pool identical across
    fractions and mirrors the real use case). The held-out experiment's unlabelled windows are
    never used.
  * Preprocessing is inside the pipeline, so it is fitted only on training data (labelled subset,
    plus accepted pseudo-labelled training windows in later self-training iterations).
  * The held-out experiment is untouched until prediction; its labels are only used to score.
    No threshold or hyperparameter is chosen using held-out data (0.90 is pre-declared).

Usage:
    python -m src.semi_supervised
"""

from __future__ import annotations

import argparse
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.semi_supervised import SelfTrainingClassifier

from src import config
from src.advanced_evaluation import FEATURE_SETS, NON_FEATURES, load_combined, paired_within_run, summarise_within_run
from src.advanced_features import assert_finite
from src.evaluation import aggregate, build_models, loeo_folds, score, validate_folds
from src.run_level import POS_LABEL, run_summary, segment_ids, segment_summary, within_run_discrimination

OUTPUT_DIR = config.RESULTS_DIR / "real_data_semi_supervised"
BASELINE_AGG = config.RESULTS_DIR / "real_data_advanced_features" / "aggregate_metrics.csv"
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
THRESHOLD = 0.90
MAX_ITER = 10
SEED = config.RANDOM_SEED
FEATURES = FEATURE_SETS["original_plus_advanced"]          # 46 single-window features


def base_lr():
    return build_models(SEED)["Logistic Regression"]


# --------------------------------------------------------------------------- sampling
def sample_labelled(train_idx: np.ndarray, y: np.ndarray, fraction: float, seed: int = SEED) -> np.ndarray:
    """Stratified subset of the labelled training indices (sorted)."""
    if fraction >= 1.0:
        return np.sort(train_idx)
    sub, _ = train_test_split(train_idx, train_size=fraction, stratify=y[train_idx], random_state=seed)
    return np.sort(sub)


def training_indices(df: pd.DataFrame, fold, fraction: float, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """(labelled subset, unlabelled pool) for one fold — both from training experiments only."""
    y = df["label"].to_numpy()
    exp = df["exp_id"].to_numpy()
    lab = sample_labelled(fold.train_idx, y, fraction, seed)
    unl = np.flatnonzero((y == -1) & (exp != fold.test_experiment))
    assert not (exp[lab] == fold.test_experiment).any() and not (exp[unl] == fold.test_experiment).any()
    assert set(np.unique(y[lab])) <= {0, 1} and (y[unl] == -1).all()
    return lab, unl


# --------------------------------------------------------------------------- one fold
def fit_fold(df: pd.DataFrame, X: pd.DataFrame, fold, fraction: float, method: str,
             base_factory: Callable = base_lr, seed: int = SEED,
             threshold: float = THRESHOLD, max_iter: int = MAX_ITER) -> dict:
    y = df["label"].to_numpy()
    lab, unl = training_indices(df, fold, fraction, seed)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if method == "supervised":
            model = clone(base_factory()).fit(X.iloc[lab], y[lab])
            pseudo = {"unlabelled_pool": 0, "pseudo_labels": 0, "pseudo_bad": 0, "pseudo_good": 0,
                      "iterations": 0, "termination": "n/a", "pseudo_idx": np.array([], dtype=int),
                      "pseudo_y": np.array([], dtype=int)}
        elif method == "self_training":
            tr = np.r_[lab, unl]
            y_tr = np.r_[y[lab], np.full(len(unl), -1)]
            model = SelfTrainingClassifier(estimator=clone(base_factory()), criterion="threshold",
                                           threshold=threshold, max_iter=max_iter)
            model.fit(X.iloc[tr], y_tr)
            new = model.labeled_iter_ > 0                       # accepted pseudo-labels
            pidx, py = tr[new], model.transduction_[new]
            assert np.isin(pidx, unl).all()                     # only training-experiment unlabelled rows
            pseudo = {"unlabelled_pool": len(unl), "pseudo_labels": int(new.sum()),
                      "pseudo_bad": int((py == 0).sum()), "pseudo_good": int((py == 1).sum()),
                      "iterations": int(model.n_iter_), "termination": model.termination_condition_,
                      "pseudo_idx": pidx, "pseudo_y": py}
        else:
            raise ValueError(method)
    warns = [f"{wi.category.__name__}: {str(wi.message)[:100]}" for wi in w]
    return {"model": model, "labelled_idx": lab, "unlabelled_idx": unl, "pseudo": pseudo, "warnings": warns}


# --------------------------------------------------------------------------- full run
def run(df: pd.DataFrame, fractions=FRACTIONS, base_factory: Callable = base_lr, seed: int = SEED,
        threshold: float = THRESHOLD, max_iter: int = MAX_ITER, verbose: bool = True) -> dict:
    df = df.reset_index(drop=True)
    if set(FEATURES) & NON_FEATURES:
        raise ValueError("metadata in features")
    X = df[FEATURES]
    assert_finite(X, "semi-supervised features")
    folds = loeo_folds(df)
    validate_folds(df, folds)
    y = df["label"].to_numpy()
    exp = df["exp_id"].to_numpy()
    seg = segment_ids(df)

    fold_rows, pseudo_rows, win_parts, warns = [], [], [], []
    for frac in fractions:
        for f in folds:
            held = np.flatnonzero(exp == f.test_experiment)
            for method in ("supervised", "self_training"):
                t0 = time.time()
                r = fit_fold(df, X, f, frac, method, base_factory, seed, threshold, max_iter)
                Xh = X.iloc[held]
                pred = r["model"].predict(Xh).astype(np.int8)
                p_bad = r["model"].predict_proba(Xh)[:, list(r["model"].classes_).index(POS_LABEL)]
                lab = y[held] != -1
                m = score(y[held][lab], pred[lab])
                arm = f"{method}_{int(frac * 100)}pct"
                ps = {k: v for k, v in r["pseudo"].items() if k not in ("pseudo_idx", "pseudo_y")}
                fold_rows.append({"arm": arm, "method": method, "labelled_fraction": frac,
                                  "test_experiment": f.test_experiment, "n_labelled_train": len(r["labelled_idx"]),
                                  "n_unlabelled_pool": ps["unlabelled_pool"], "n_pseudo_labels": ps["pseudo_labels"],
                                  "n_test": int(lab.sum()), **m, "fit_seconds": round(time.time() - t0, 2)})
                if method == "self_training":
                    ly = y[r["labelled_idx"]]
                    pseudo_rows.append({"labelled_fraction": frac, "test_experiment": f.test_experiment,
                                        "n_labelled_train": len(ly),
                                        "labelled_bad_share": float((ly == 0).mean()), **ps,
                                        "accepted_share_of_pool": ps["pseudo_labels"] / max(ps["unlabelled_pool"], 1),
                                        "pseudo_bad_share": ps["pseudo_bad"] / max(ps["pseudo_labels"], 1)})
                win_parts.append(pd.DataFrame({
                    "row": held, "model": arm, "test_experiment": f.test_experiment, "exp_id": exp[held],
                    "welding_run_id": df["welding_run_id"].to_numpy()[held], "label": y[held],
                    "y_pred": pred, "p_bad": p_bad, "segment": seg[held]}))
                warns += [f"{arm} exp {f.test_experiment}: {wm}" for wm in r["warnings"]]
                if verbose:
                    print(f"  {arm:22s} | exp {f.test_experiment} | labelled {len(r['labelled_idx']):7,d} | "
                          f"pseudo {ps['pseudo_labels']:7,d} | bal {m['balanced_accuracy']:.4f} | F1 {m['f1']:.4f} | "
                          f"{time.time() - t0:5.1f}s", flush=True)

    fm = pd.DataFrame(fold_rows)
    win = pd.concat(win_parts, ignore_index=True)
    lab_win = win[win["label"] != -1].rename(columns={"label": "y_true"})
    agg = aggregate(fm.rename(columns={"arm": "model"}), lab_win).rename(columns={"model": "arm"})
    wrd = within_run_discrimination(segment_summary(win), run_summary(win))
    wrd = wrd.rename(columns={"model": "arm"})
    return {"fold_metrics": fm, "aggregate": agg, "pseudo": pd.DataFrame(pseudo_rows), "within_run": wrd,
            "window_predictions": win, "warnings": warns}


# --------------------------------------------------------------------------- report
def comparison_table(agg: pd.DataFrame) -> pd.DataFrame:
    a = agg.copy()
    a["method"] = a["arm"].str.rsplit("_", n=1).str[0]
    a["fraction"] = a["arm"].str.rsplit("_", n=1).str[1]
    keys = ["pooled_balanced_accuracy", "pooled_f1", "pooled_precision", "pooled_recall", "pooled_accuracy"]
    t = a.pivot(index="fraction", columns="method", values=keys)
    out = pd.DataFrame(index=t.index)
    for k in keys:
        out[f"{k}_sup"] = t[(k, "supervised")]
        out[f"{k}_self"] = t[(k, "self_training")]
        out[f"{k}_delta"] = out[f"{k}_self"] - out[f"{k}_sup"]
    return out.loc[sorted(out.index, key=lambda s: int(s.rstrip("pct")))]


def per_fold_deltas(fm: pd.DataFrame) -> pd.DataFrame:
    p = fm.pivot_table(index=["labelled_fraction", "test_experiment"], columns="method",
                       values="balanced_accuracy")
    p["delta_self_minus_sup"] = p["self_training"] - p["supervised"]
    return p.reset_index()


def format_report(res, comp, deltas, wr_sum, paired, baseline_check, runtime) -> str:
    fm, agg, ps = res["fold_metrics"], res["aggregate"], res["pseudo"]
    f4 = lambda v: f"{v:.4f}"   # noqa: E731
    cm = fm[["arm", "test_experiment", "tn_bad_as_bad", "fp_bad_as_good", "fn_good_as_bad", "tp_good_as_good"]]
    L = ["WeldSense-ML — SEMI-SUPERVISED (SELF-TRAINING) vs SUPERVISED LOGISTIC REGRESSION (REAL DATA)",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
         "",
         "PROTOCOL",
         "  - Leave-One-Experiment-Out (same 4 folds as all earlier stages); 46 single-window features.",
         "  - Base model = baseline LR pipeline (StandardScaler + LR, class_weight='balanced', seed 42).",
         f"  - Self-training: sklearn SelfTrainingClassifier, criterion='threshold', threshold={THRESHOLD} "
         f"(pre-declared), max_iter={MAX_ITER}.",
         "  - Labelled fractions 10/25/50/100%: stratified sample of the training experiments' labelled",
         f"    windows, random_state={SEED}; identical subset for supervised and self-training arms.",
         "  - Unlabelled pool: label -1 windows of the TRAINING experiments only. Held-out experiment's",
         "    windows (labelled or not) are never used in fitting or pseudo-labelling.",
         "  - Scoring: labelled windows of the held-out experiment; positive class = BAD (0).",
         "",
         "BASELINE CHECK",
         f"  {baseline_check}",
         "",
         "=" * 78,
         "AGGREGATE COMPARISON (pooled out-of-fold over 4 held-out experiments)",
         "=" * 78,
         comp[[c for c in comp.columns if c.startswith("pooled_balanced_accuracy") or c.startswith("pooled_f1")]
              ].to_string(float_format=f4),
         "",
         "Per-fold balanced accuracy (self-training minus supervised):",
         deltas.to_string(index=False, float_format=f4),
         "",
         "Full aggregate metrics:",
         agg[["arm", "pooled_accuracy", "pooled_precision", "pooled_recall", "pooled_f1",
              "pooled_balanced_accuracy", "mean_balanced_accuracy", "std_balanced_accuracy"]
             ].to_string(index=False, float_format=f4),
         "",
         "PER-FOLD METRICS",
         fm[["arm", "test_experiment", "n_labelled_train", "n_unlabelled_pool", "n_pseudo_labels", "n_test",
             "accuracy", "precision", "recall", "f1", "balanced_accuracy"]].to_string(index=False, float_format=f4),
         "",
         "CONFUSION MATRICES (rows actual [bad, good]; cols predicted [bad, good])",
         cm.to_string(index=False),
         "",
         "PSEUDO-LABELS (self-training; training-experiment unlabelled windows only)",
         ps.to_string(index=False, float_format=f4),
         "",
         "=" * 78,
         "WITHIN-RUN DISCRIMINATION (mixed-label runs; separate diagnostic)",
         "=" * 78,
         wr_sum.rename(columns={"feature_set": "arm"}).to_string(index=False, float_format=lambda v: f"{v:.2f}"),
         "",
         "Paired change per mixed run, self-training vs supervised at the same fraction (exploratory):",
         paired.to_string(index=False, float_format=lambda v: f"{v:.4g}"),
         "",
         "WARNINGS DURING FITTING",
         "  " + ("\n  ".join(sorted(set(res["warnings"]))) if res["warnings"] else "none"),
         "",
         "LIMITATIONS",
         "  - One subsampling seed per fraction; 4 folds; differences of ~0.01 are within fold-to-fold noise.",
         "  - Pseudo-label correctness cannot be checked: the pool is genuinely unlabelled.",
         "  - Threshold 0.90 is a single pre-declared value; not tuned (tuning would need a validation",
         "    split inside the training experiments).",
         "  - Self-training reinforces the model's own decision rule; it cannot fix the experiment shift",
         "    or the lack of within-run discrimination by itself.",
         "",
         f"Runtime: {runtime:.1f} s"]
    return "\n".join(L) + "\n"


def baseline_check(agg: pd.DataFrame) -> str:
    if not BASELINE_AGG.exists():
        return f"{BASELINE_AGG} not found"
    b = pd.read_csv(BASELINE_AGG)
    ref = b[(b["feature_set"] == "original_plus_advanced") & (b["model"] == "Logistic Regression")].iloc[0]
    ours = agg[agg["arm"] == "supervised_100pct"].iloc[0]
    same = np.isclose(ref["pooled_balanced_accuracy"], ours["pooled_balanced_accuracy"], rtol=0, atol=1e-12)
    return (f"supervised_100pct pooled balanced accuracy {ours['pooled_balanced_accuracy']:.4f} vs saved "
            f"single-window 46-feature LR baseline {ref['pooled_balanced_accuracy']:.4f}: "
            f"{'IDENTICAL' if same else 'DIFFERENT'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-training vs supervised LR (LOEO, real data).")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (OUTPUT_DIR / "evaluation_report.txt").exists() and not a.overwrite:
        raise FileExistsError(f"{OUTPUT_DIR}/evaluation_report.txt exists; pass --overwrite")
    t0 = time.time()
    df = load_combined()
    print(f"Loaded {len(df):,} windows ({(df['label'] == -1).sum():,} unlabelled)")
    res = run(df)
    comp = comparison_table(res["aggregate"])
    deltas = per_fold_deltas(res["fold_metrics"])
    wrd = res["within_run"].rename(columns={"arm": "model"}).assign(feature_set=lambda d: d["model"])
    wr_sum = summarise_within_run(wrd.assign(model="Logistic Regression"))
    paired = pd.concat([
        paired_within_run(wrd.assign(model="Logistic Regression"), f"supervised_{p}pct", f"self_training_{p}pct")
        .assign(fraction=f"{p}pct") for p in (10, 25, 50, 100)], ignore_index=True)
    check = baseline_check(res["aggregate"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    res["fold_metrics"].to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)
    res["aggregate"].to_csv(OUTPUT_DIR / "aggregate_metrics.csv", index=False)
    res["pseudo"].to_csv(OUTPUT_DIR / "pseudo_label_summary.csv", index=False)
    res["within_run"].to_csv(OUTPUT_DIR / "within_run_discrimination.csv", index=False)
    wr_sum.to_csv(OUTPUT_DIR / "within_run_summary.csv", index=False)
    comp.to_csv(OUTPUT_DIR / "supervised_vs_self_training.csv")
    report = format_report(res, comp, deltas, wr_sum, paired, check, time.time() - t0)
    (OUTPUT_DIR / "evaluation_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
