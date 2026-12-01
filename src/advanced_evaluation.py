"""Fair comparison: original 14 features vs original 14 + 32 advanced features (REAL data).

* Exactly the same Leave-One-Experiment-Out folds (src.evaluation.loeo_folds) and the same
  model definitions/seeds (src.evaluation.build_models) as the baseline.
* Labels 0/1 only for fitting and window-level scoring; -1 windows are predicted (by the
  held-out model) only so run-level summaries can describe them.
* No threshold or hyperparameter tuning; model default decisions.
* Metadata (source_row, label, exp_id, welding_run_id) is never a model input.
* Features must be finite; non-finite values raise instead of reaching a model.

Primary diagnostic (kept separate from window metrics): within-run discrimination on
MIXED-label runs — predicted-bad % on a run's bad segments minus on its good segments.

Sanity check: the "original_14" arm must reproduce results/real_data_baselines/fold_metrics.csv
and results/real_data_run_level/within_run_discrimination.csv exactly.

Usage:
    python -m src.advanced_evaluation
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
from scipy.stats import binomtest, wilcoxon
from sklearn.base import clone

from src import config
from src.advanced_features import ADVANCED_FEATURE_COLUMNS, assert_finite
from src.evaluation import OUTPUT_DIR as BASELINE_DIR
from src.evaluation import aggregate, build_models, loeo_folds, score, validate_folds
from src.extract_advanced_features import ADV_OUTPUT_PATH, ADV_RESULTS_DIR
from src.extract_real_features import FEATURE_COLUMNS, METADATA_COLS
from src.run_level import OUTPUT_DIR as RUN_LEVEL_DIR
from src.run_level import POS_LABEL, RUN_KEY, run_summary, segment_ids, segment_summary, within_run_discrimination

FEATURE_SETS = {
    "original_14": list(FEATURE_COLUMNS),
    "original_plus_advanced": list(FEATURE_COLUMNS) + list(ADVANCED_FEATURE_COLUMNS),
}
NON_FEATURES = set(METADATA_COLS) | {"source_row"}


# --------------------------------------------------------------------------- data
def load_combined(orig_path: Path = config.REAL_FEATURES_PATH, adv_path: Path = ADV_OUTPUT_PATH) -> pd.DataFrame:
    orig = pd.read_parquet(orig_path)
    adv = pd.read_parquet(adv_path)
    return combine(orig, adv)


def combine(orig: pd.DataFrame, adv: pd.DataFrame) -> pd.DataFrame:
    """Join on CSV row order. Original file has no row id, so require it to be complete
    (row i == CSV data row i) and the advanced file's source_row to be 0..n-1."""
    if len(orig) != len(adv):
        raise ValueError(f"row counts differ: original {len(orig)} vs advanced {len(adv)}")
    if not np.array_equal(adv["source_row"].to_numpy(), np.arange(len(adv))):
        raise ValueError("advanced features are not a complete, ordered copy of the CSV rows")
    for c in METADATA_COLS:
        if not np.array_equal(orig[c].to_numpy(), adv[c].to_numpy()):
            raise ValueError(f"metadata column {c} differs between files -> rows misaligned")
    return pd.concat([orig.reset_index(drop=True), adv[ADVANCED_FEATURE_COLUMNS].reset_index(drop=True)], axis=1)


# --------------------------------------------------------------------------- evaluation
def evaluate_feature_set(df: pd.DataFrame, columns: list[str],
                         model_factory: Callable[[], dict] = build_models,
                         verbose: bool = True, label: str = "") -> dict:
    if set(columns) & NON_FEATURES:
        raise ValueError(f"metadata used as features: {set(columns) & NON_FEATURES}")
    df = df.reset_index(drop=True)
    X = df[columns]
    assert_finite(X, f"feature set {label or columns[:3]}")
    folds = loeo_folds(df)
    validate_folds(df, folds)
    y = df["label"].to_numpy()
    exp = df["exp_id"].to_numpy()
    seg = segment_ids(df)

    fold_rows, win_parts, warns, importances = [], [], [], []
    for f in folds:
        if not f.valid:
            raise ValueError(f"fold exp {f.test_experiment} invalid: {f.problems}")
        held = np.flatnonzero(exp == f.test_experiment)
        for name, proto in model_factory().items():
            t0 = time.time()
            model = clone(proto)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                model.fit(X.iloc[f.train_idx], y[f.train_idx])
            warns += [f"{label} {name} exp {f.test_experiment}: {wi.category.__name__}: {str(wi.message)[:120]}"
                      for wi in w]
            Xh = X.iloc[held]
            pred = model.predict(Xh).astype(np.int8)
            p_bad = model.predict_proba(Xh)[:, list(model.classes_).index(POS_LABEL)]
            lab = y[held] != -1
            m = score(y[held][lab], pred[lab])
            fold_rows.append({"feature_set": label, "model": name, "test_experiment": f.test_experiment,
                              "n_features": len(columns), "n_train": len(f.train_idx), "n_test": int(lab.sum()),
                              **m, "fit_seconds": round(time.time() - t0, 2)})
            win_parts.append(pd.DataFrame({
                "row": held, "model": name, "test_experiment": f.test_experiment, "exp_id": exp[held],
                "welding_run_id": df["welding_run_id"].to_numpy()[held], "label": y[held],
                "y_pred": pred, "p_bad": p_bad, "segment": seg[held]}))
            clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
            if hasattr(clf, "feature_importances_"):
                importances.append(pd.Series(clf.feature_importances_, index=columns, name=f.test_experiment))
            if verbose:
                print(f"  [{label}] {name:20s} | exp {f.test_experiment} | {len(columns)} feats | "
                      f"acc {m['accuracy']:.3f} | bal {m['balanced_accuracy']:.3f} | F1 {m['f1']:.3f} | "
                      f"{time.time() - t0:5.1f}s", flush=True)

    win = pd.concat(win_parts, ignore_index=True)
    fm = pd.DataFrame(fold_rows)
    lab = win[win["label"] != -1].rename(columns={"label": "y_true"})
    agg = aggregate(fm, lab)
    agg.insert(0, "feature_set", label)
    runs = run_summary(win)
    segs = segment_summary(win)
    wrd = within_run_discrimination(segs, runs)
    wrd.insert(0, "feature_set", label)
    imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False) if importances else None
    return {"fold_metrics": fm, "aggregate": agg, "window_predictions": win, "runs": runs,
            "within_run": wrd, "warnings": warns, "rf_importance": imp}


def summarise_within_run(wrd: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fs, model), g in wrd.groupby(["feature_set", "model"], sort=False):
        for scope, gs in [("all experiments", g)] + [(f"exp {e}", ge) for e, ge in g.groupby("exp_id")]:
            d = gs["difference_pts"]
            rows.append({"feature_set": fs, "model": model, "scope": scope, "mixed_runs": len(gs),
                         "median_difference_pts": d.median(), "mean_difference_pts": d.mean(),
                         "pct_runs_bad_higher": 100 * (d > 0).mean(),
                         "pct_runs_abs_difference_below_5": 100 * (d.abs() < 5).mean()})
    return pd.DataFrame(rows)


def paired_within_run(wrd: pd.DataFrame, base: str = "original_14",
                      new: str = "original_plus_advanced") -> pd.DataFrame:
    """Per mixed run, change in difference_pts (new - base). Exploratory paired tests."""
    rows = []
    key = ["model"] + RUN_KEY
    a = wrd[wrd["feature_set"] == base].set_index(key)["difference_pts"]
    b = wrd[wrd["feature_set"] == new].set_index(key)["difference_pts"]
    both = pd.concat({"base": a, "new": b}, axis=1).dropna()
    for model, g in both.groupby(level="model", sort=False):
        delta = g["new"] - g["base"]
        nz = delta[delta != 0]
        rows.append({"model": model, "mixed_runs": len(g), "median_change_pts": delta.median(),
                     "mean_change_pts": delta.mean(), "runs_improved": int((delta > 0).sum()),
                     "runs_worse": int((delta < 0).sum()), "runs_unchanged": int((delta == 0).sum()),
                     "sign_test_p": binomtest(int((nz > 0).sum()), len(nz)).pvalue if len(nz) else np.nan,
                     "wilcoxon_p": wilcoxon(nz).pvalue if len(nz) >= 5 else np.nan})
    return pd.DataFrame(rows)


def consistency_with_baseline(res_orig: dict) -> list[str]:
    msgs = []
    p = BASELINE_DIR / "fold_metrics.csv"
    if p.exists():
        old = pd.read_csv(p).sort_values(["model", "test_experiment"]).reset_index(drop=True)
        new = res_orig["fold_metrics"].sort_values(["model", "test_experiment"]).reset_index(drop=True)
        cols = ["n_train", "n_test", "accuracy", "precision", "recall", "f1", "balanced_accuracy",
                "tn_bad_as_bad", "fp_bad_as_good", "fn_good_as_bad", "tp_good_as_good"]
        same = len(old) == len(new) and np.allclose(old[cols].to_numpy(float), new[cols].to_numpy(float),
                                                    rtol=0, atol=1e-12)
        msgs.append(f"original_14 fold metrics vs {p.relative_to(config.PROJECT_ROOT)}: "
                    f"{'IDENTICAL' if same else 'DIFFERENT'}")
    p = RUN_LEVEL_DIR / "within_run_discrimination.csv"
    if p.exists():
        old = pd.read_csv(p).sort_values(["model"] + RUN_KEY).reset_index(drop=True)
        new = res_orig["within_run"].drop(columns="feature_set").sort_values(["model"] + RUN_KEY).reset_index(drop=True)
        same = len(old) == len(new) and np.allclose(old["difference_pts"], new["difference_pts"], atol=1e-9)
        msgs.append(f"original_14 within-run differences vs {p.relative_to(config.PROJECT_ROOT)}: "
                    f"{'IDENTICAL' if same else 'DIFFERENT'}")
    return msgs


# --------------------------------------------------------------------------- report
def format_report(fm, agg, wr_sum, paired, consistency, warns, imp, runtime) -> str:
    f4 = lambda v: f"{v:.4f}"   # noqa: E731
    L = ["WeldSense-ML — ADVANCED FEATURES vs ORIGINAL 14 (REAL DATA, LOEO)",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
         "",
         "PROTOCOL",
         "  - Same 4 Leave-One-Experiment-Out folds and same model definitions/seeds as the baseline.",
         "  - Fit/score on labels 0/1 only; -1 never used for fitting or scoring.",
         "  - Metadata (source_row, label, exp_id, welding_run_id) never used as features.",
         "  - No threshold or hyperparameter tuning. Positive class for P/R/F1 = BAD (0).",
         f"  - Feature sets: original_14 ({len(FEATURE_SETS['original_14'])}), "
         f"original_plus_advanced ({len(FEATURE_SETS['original_plus_advanced'])}).",
         "",
         "CONSISTENCY WITH SAVED BASELINE",
         *[f"  {m}" for m in consistency],
         "",
         "=" * 78,
         "PRIMARY DIAGNOSTIC — WITHIN-RUN DISCRIMINATION (mixed-label runs only)",
         "difference = predicted-bad % on bad segments minus on good segments of the SAME run",
         "=" * 78,
         wr_sum.to_string(index=False, float_format=lambda v: f"{v:.2f}"),
         "",
         "Paired change per mixed run (advanced - original; exploratory, 58 runs, not corrected for",
         "multiple comparisons; runs within an experiment are not independent):",
         paired.to_string(index=False, float_format=lambda v: f"{v:.4g}"),
         "",
         "=" * 78,
         "WINDOW-LEVEL CLASSIFICATION (labelled windows; separate from the diagnostic above)",
         "=" * 78,
         fm[["feature_set", "model", "test_experiment", "n_features", "n_train", "n_test", "accuracy",
             "precision", "recall", "f1", "balanced_accuracy"]].to_string(index=False, float_format=f4),
         "",
         "Aggregate (pooled out-of-fold):",
         agg[["feature_set", "model", "pooled_accuracy", "pooled_precision", "pooled_recall", "pooled_f1",
              "pooled_balanced_accuracy", "mean_balanced_accuracy", "std_balanced_accuracy"]
             ].to_string(index=False, float_format=f4),
         ""]
    if imp is not None:
        L += ["Random Forest mean feature importance across folds (original_plus_advanced), top 15:",
              imp.head(15).to_string(float_format=f4), ""]
    L += ["WARNINGS DURING FITTING",
          "  " + ("\n  ".join(warns) if warns else "none"),
          "",
          "LIMITATIONS",
          "  - 4 experiments / 58 mixed runs: small effective sample; per-experiment numbers are noisy.",
          "  - Segments come from labels (oracle segmentation); the diagnostic is not a deployable procedure.",
          "  - FFT resolution is 500 Hz for 2 ms windows; slower phenomena are not resolved.",
          "  - Fallback values (0) for constant windows / no I >= 5 A; counts are in feature_extraction_report.txt.",
          "",
          f"Runtime: {runtime:.1f} s"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare original vs advanced features (LOEO).")
    ap.add_argument("--output-dir", type=Path, default=ADV_RESULTS_DIR)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if (a.output_dir / "evaluation_report.txt").exists() and not a.overwrite:
        raise FileExistsError(f"{a.output_dir}/evaluation_report.txt exists; pass --overwrite")

    t0 = time.time()
    df = load_combined()
    print(f"Loaded {len(df):,} rows; alignment between original and advanced features verified.")
    results = {name: evaluate_feature_set(df, cols, label=name) for name, cols in FEATURE_SETS.items()}

    fm = pd.concat([r["fold_metrics"] for r in results.values()], ignore_index=True)
    agg = pd.concat([r["aggregate"] for r in results.values()], ignore_index=True)
    wrd = pd.concat([r["within_run"] for r in results.values()], ignore_index=True)
    wr_sum = summarise_within_run(wrd)
    paired = paired_within_run(wrd)
    consistency = consistency_with_baseline(results["original_14"])
    warns = sum((r["warnings"] for r in results.values()), [])
    imp = results["original_plus_advanced"]["rf_importance"]

    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fm.to_csv(out / "fold_metrics.csv", index=False)
    agg.to_csv(out / "aggregate_metrics.csv", index=False)
    wrd.to_csv(out / "within_run_discrimination.csv", index=False)
    wr_sum.to_csv(out / "within_run_summary.csv", index=False)
    paired.to_csv(out / "within_run_paired_change.csv", index=False)
    if imp is not None:
        imp.rename("mean_importance").to_csv(out / "rf_feature_importance.csv", index_label="feature")
    report = format_report(fm, agg, wr_sum, paired, consistency, warns, imp, time.time() - t0)
    (out / "evaluation_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
