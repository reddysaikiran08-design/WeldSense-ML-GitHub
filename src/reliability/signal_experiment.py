"""Signal branch reliability experiment (nested Leave-One-Experiment-Out; no test-experiment tuning).

Model under study: the existing 46-feature Logistic Regression (StandardScaler + balanced LR, seed 42)
and its SAVED held-out predictions (results/real_data_models/heldout_lr46_window_predictions.parquet).
Existing decisions (y_pred = argmax of the raw probability) are never changed.

For each outer fold (held-out experiment e, training experiments T = the other three):
  1. Integrity: refit the outer LR on T and check it reproduces the saved held-out P(bad) of e.
  2. Inner LOEO inside T: for each j in T, fit LR on T minus j and predict j. These out-of-fold
     predictions imitate "a new experiment" without touching e.
  3. Calibration of P(bad) is fitted on the inner out-of-fold predictions only. The method is chosen by
     leave-one-inner-experiment-out NLL (identity / temperature / Platt / isotonic).
  4. Novelty: Mahalanobis distance (Ledoit-Wolf) on the 46 standardised features of T's labelled
     windows. Threshold = 0.99 quantile on 20 % of T's runs held out from an 80 % reference (run-level
     split, seed 42). In the inner loop the same construction is repeated for every T minus j.
  5. Policy thresholds (tau_u = 0.90 quantile of inner uncertainty; tau_r for a 70 % automated share)
     are fitted on the inner predictions.
  6. Everything is then applied once to the saved held-out predictions of e and evaluated there.

Definitions (per window, labelled windows only in the evaluation)
  q       calibrated P(bad)
  c       calibrated probability that the EXISTING decision is correct: q if y_pred = bad, else 1 - q
  u       uncertainty = 1 - c
  error   1 if y_pred != label
Results go to results/reliability/signal/ (refuses to overwrite unless --overwrite).

Usage:  python -m src.reliability.signal_experiment [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit

from src import config
from src.advanced_evaluation import load_combined
from src.evaluation import POS_LABEL, build_models
from src.final_model import FEATURES, HELDOUT_PATH, MODEL_NAME
from src.reliability import calibration as rc
from src.reliability import metrics as rm
from src.reliability import novelty as rn
from src.reliability import policy as rp

OUT = config.RESULTS_DIR / "reliability" / "signal"
SEED = 42
UNC_QUANTILE = 0.90
NOVELTY_QUANTILE = 0.99
REF_RUN_SHARE = 0.8
TARGET_COVERAGE = 0.70
CAL_METHODS = ("identity", "temperature", "platt", "isotonic")
W_GRID = (1.0, 0.8, 0.6, 0.4, 0.2)          # candidate IPS uncertainty weights (chosen on inner data)
N_BOOT = 1000


# --------------------------------------------------------------------------- helpers
def fit_predict(X: pd.DataFrame, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Same code path as src.advanced_evaluation.evaluate_feature_set (DataFrame .iloc). LBFGS stops at
    a tolerance, so the input memory layout matters: a C-ordered NumPy copy converges to a slightly
    different solution (max |dP| 0.02 on experiment 1); this path reproduces the saved predictions."""
    model = clone(build_models()[MODEL_NAME])
    model.fit(X.iloc[train], y[train])
    return model.predict_proba(X.iloc[test])[:, list(model.classes_).index(POS_LABEL)]


def run_keys(df: pd.DataFrame) -> np.ndarray:
    return (df["exp_id"].astype(np.int64) * 100_000 + df["welding_run_id"].astype(np.int64)).to_numpy()


def novelty_model(X: np.ndarray, ref_rows: np.ndarray, runs: np.ndarray) -> tuple[rn.MahalanobisNovelty, dict]:
    """Reference = ref_rows. Threshold from an 80/20 run-level split of the reference rows."""
    gss = GroupShuffleSplit(n_splits=1, train_size=REF_RUN_SHARE, random_state=SEED)
    a, b = next(gss.split(ref_rows, groups=runs[ref_rows]))
    part = rn.MahalanobisNovelty(NOVELTY_QUANTILE).fit(X[ref_rows[a]])
    held_scores = part.score(X[ref_rows[b]])
    tau = float(np.quantile(held_scores, NOVELTY_QUANTILE))
    full = rn.MahalanobisNovelty(NOVELTY_QUANTILE).fit(X[ref_rows])
    full.threshold_ = tau
    return full, {"part": part, "heldout_rows": ref_rows[b], "heldout_scores": held_scores, "tau": tau}


def decision_conf(q_bad: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.where(y_pred == POS_LABEL, q_bad, 1 - q_bad)


def cluster_bootstrap(groups: np.ndarray, fn, n: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Resample whole groups (welding runs) with replacement; fn(index array) -> float."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        out[b] = fn(np.concatenate([members[k] for k in pick]))
    return out


def downsample_curve(rc_df: pd.DataFrame, n: int = 300) -> pd.DataFrame:
    if len(rc_df) <= n:
        return rc_df
    idx = np.unique(np.r_[np.linspace(0, len(rc_df) - 1, n).astype(int), len(rc_df) - 1])
    return rc_df.iloc[idx]


# --------------------------------------------------------------------------- experiment
def run(overwrite: bool = False, verbose: bool = True) -> dict:
    if OUT.exists() and any(OUT.iterdir()) and not overwrite:
        raise FileExistsError(f"{OUT} exists; pass --overwrite")
    t0 = time.time()
    df = load_combined().reset_index(drop=True)
    Xdf = df[FEATURES]                                   # model fits: original DataFrame code path
    X = Xdf.to_numpy(np.float64)                         # novelty statistics only
    y = df["label"].to_numpy()
    exp = df["exp_id"].to_numpy()
    runs = run_keys(df)
    labelled = np.isin(y, (0, 1))
    saved = pd.read_parquet(HELDOUT_PATH)
    if not (np.array_equal(saved["row"].to_numpy(), np.arange(len(df)))
            and np.array_equal(saved["label"].to_numpy(), y) and np.array_equal(saved["exp_id"].to_numpy(), exp)):
        raise RuntimeError("saved held-out predictions are not aligned with the processed features")
    p_saved, y_pred = saved["p_bad"].to_numpy(), saved["y_pred"].to_numpy()

    cols = {k: np.full(len(df), np.nan) for k in ("q_bad", "confidence_calibrated", "confidence", "uncertainty",
                                                  "novelty_d", "novelty_v", "ips")}
    state = np.full(len(df), "", dtype=object)
    alt_q = {m: np.full(len(df), np.nan) for m in CAL_METHODS}
    fold_info, novelty_rows = [], []

    for e in sorted(np.unique(exp).tolist()):
        T = [t for t in sorted(np.unique(exp).tolist()) if t != e]
        held = np.flatnonzero(exp == e)
        tr = np.flatnonzero(labelled & (exp != e))
        fe = time.time()
        # 1. integrity of the outer predictions
        p_ref = fit_predict(Xdf, y, tr, held)
        refit_diff = float(np.abs(p_ref - p_saved[held]).max())
        if refit_diff > 1e-6:
            raise RuntimeError(f"outer refit for experiment {e} does not reproduce the saved predictions ({refit_diff})")
        # 2. inner LOEO
        inner_p, inner_y, inner_g, inner_pred, inner_v = [], [], [], [], []
        for j in T:
            tr_j = np.flatnonzero(labelled & np.isin(exp, [t for t in T if t != j]))
            te_j = np.flatnonzero(labelled & (exp == j))
            p_j = fit_predict(Xdf, y, tr_j, te_j)
            nov_j, _ = novelty_model(X, tr_j, runs)
            inner_p.append(p_j); inner_y.append((y[te_j] == POS_LABEL).astype(float))
            inner_g.append(np.full(te_j.size, j)); inner_pred.append(np.where(p_j >= 0.5, POS_LABEL, 1 - POS_LABEL))
            inner_v.append(nov_j.score(X[te_j]) / nov_j.threshold_)
        ip, iy, ig, ipred, iv = map(np.concatenate, (inner_p, inner_y, inner_g, inner_pred, inner_v))
        # 3. calibration selected and fitted on inner predictions only
        best, sel_rows = rc.select_calibrator(ip, iy, ig, methods=CAL_METHODS, n_splits=len(T))
        cross_q = np.empty_like(ip)
        for j in T:
            m = ig == j
            cross_q[m] = rc.Calibrator(best).fit(ip[~m], iy[~m]).predict(ip[m])
        cal = rc.Calibrator(best).fit(ip, iy)
        for m in CAL_METHODS:
            alt_q[m][held] = rc.Calibrator(m).fit(ip, iy).predict(p_saved[held])
        # 5. policy choices and thresholds from inner predictions only:
        #    (a) uncertainty source: raw or calibrated confidence, whichever ranks inner errors better (AURC)
        #    (b) IPS uncertainty weight w_u from W_GRID, by inner AURC of the IPS
        ierr = (ipred != np.where(iy == 1, POS_LABEL, 1 - POS_LABEL)).astype(float)
        iu_opts = {"raw": 1 - decision_conf(ip, ipred), "calibrated": 1 - decision_conf(cross_q, ipred)}
        src_aurc = {k: rm.aurc(v, ierr) for k, v in iu_opts.items()}
        unc_source = min(src_aurc, key=src_aurc.get)
        iu = iu_opts[unc_source]
        tau_u = float(np.quantile(iu, UNC_QUANTILE))
        w_aurc = {}
        for w in W_GRID:
            pw = rp.Policy(tau_u=tau_u, tau_d=1.0, w_u=w, w_d=round(1 - w, 10), target_coverage=TARGET_COVERAGE)
            w_aurc[w] = rm.aurc(rp.ips(iu, iv, pw), ierr)
        w_u = min(w_aurc, key=w_aurc.get)
        pol = rp.Policy(tau_u=tau_u, tau_d=1.0, w_u=w_u, w_d=round(1 - w_u, 10), target_coverage=TARGET_COVERAGE)
        pol.tau_r = rp.fit_review_threshold(iu, iv, pol)
        inner_states = rp.states(iu, iv, pol)
        # 4/6. novelty + application to the held-out experiment
        nov, aux = novelty_model(X, tr, runs)
        q = cal.predict(p_saved[held])
        c_cal = decision_conf(q, y_pred[held])
        c = c_cal if unc_source == "calibrated" else decision_conf(p_saved[held], y_pred[held])
        u = 1 - c
        cols["confidence_calibrated"][held] = c_cal
        d = nov.score(X[held])
        v = d / nov.threshold_
        cols["q_bad"][held], cols["confidence"][held], cols["uncertainty"][held] = q, c, u
        cols["novelty_d"][held], cols["novelty_v"][held] = d, v
        cols["ips"][held] = rp.ips(u, v, pol)
        state[held] = rp.states(u, v, pol)
        # novelty proxy: new experiment vs unseen runs of the training experiments (same 80 % reference)
        d_new = aux["part"].score(X[held[labelled[held]]])
        err_e = (y_pred[held] != y[held])[labelled[held]]
        flag_e = (v >= 1)[labelled[held]]
        novelty_rows.append({
            "test_experiment": e, "tau_d": nov.threshold_, "shrinkage": nov.shrinkage_,
            "flag_rate_heldout_runs_of_training_experiments": float(np.mean(aux["heldout_scores"] >= aux["tau"])),
            "flag_rate_new_experiment_labelled": float(flag_e.mean()),
            "flag_rate_new_experiment_all_windows": float(np.mean(v >= 1)),
            "proxy_auroc_new_experiment_vs_unseen_training_runs": rm.auroc(d_new, aux["heldout_scores"]),
            "median_d_unseen_training_runs": float(np.median(aux["heldout_scores"])),
            "median_d_new_experiment": float(np.median(d_new)),
            "error_rate_flagged": float(err_e[flag_e].mean()) if flag_e.any() else float("nan"),
            "error_rate_not_flagged": float(err_e[~flag_e].mean()) if (~flag_e).any() else float("nan"),
            "n_flagged": int(flag_e.sum()), "n_labelled": int(flag_e.size)})
        fold_info.append({
            "test_experiment": e, "training_experiments": T, "outer_refit_max_abs_diff": refit_diff,
            "calibration_selected": best, "calibration_selection_cv": sel_rows, "calibrator": cal.to_dict(),
            "uncertainty_source": unc_source, "inner_aurc_by_uncertainty_source": src_aurc,
            "inner_aurc_by_w_u": {str(k): v for k, v in w_aurc.items()},
            "policy": pol.to_dict(), "tau_d_raw": nov.threshold_, "novelty_shrinkage": nov.shrinkage_,
            "inner_windows": int(ip.size),
            "inner_state_shares": {s: float(np.mean(inner_states == s)) for s in rp.STATES},
            "inner_error_rate": float(np.mean(ipred != np.where(iy == 1, POS_LABEL, 1 - POS_LABEL))),
            "seconds": round(time.time() - fe, 1)})
        if verbose:
            print(f"  exp {e}: refit diff {refit_diff:.1e} | calibration {best} | uncertainty {unc_source} | "
                  f"w_u {w_u} | tau_u {tau_u:.3f} | "
                  f"tau_r {pol.tau_r:.1f} | tau_d {nov.threshold_:.2f} | {time.time() - fe:.0f}s", flush=True)

    # ------------------------------------------------------------------ evaluation (labelled windows)
    win = pd.DataFrame({"row": np.arange(len(df)), "test_experiment": exp, "welding_run_id": df["welding_run_id"],
                        "label": y, "y_pred": y_pred, "p_bad": p_saved, **cols, "state": state})
    L = win[labelled].reset_index(drop=True)
    err = (L.y_pred != L.label).to_numpy().astype(float)
    ybad = (L.label == POS_LABEL).to_numpy().astype(float)
    groups = run_keys(L.assign(exp_id=L.test_experiment))
    c_raw = decision_conf(L.p_bad.to_numpy(), L.y_pred.to_numpy())
    scopes = [("pooled", np.ones(len(L), bool))] + [(f"experiment {e}", (L.test_experiment == e).to_numpy())
                                                    for e in sorted(L.test_experiment.unique())]

    cal_rows, bins = [], []
    q_alt_l = {m: alt_q[m][labelled] for m in CAL_METHODS}
    for scope, m in scopes:
        candidates = [("raw (uncalibrated)", L.p_bad.to_numpy())] + \
                     [(k, q_alt_l[k]) for k in CAL_METHODS if k != "identity"] + \
                     [("selected per fold", L.q_bad.to_numpy())]
        for name, q in candidates:
            cdec = decision_conf(q[m], L.y_pred.to_numpy()[m])
            cal_rows.append({"scope": scope, "method": name, "n": int(m.sum()),
                             "ece": rm.ece(cdec, 1 - err[m]), "mce": rm.max_calibration_error(cdec, 1 - err[m], 15, 20),
                             "brier_bad": rm.brier(q[m], ybad[m]), "nll_bad": rm.nll(q[m], ybad[m]),
                             "mean_confidence": float(cdec.mean()), "accuracy": float(1 - err[m].mean())})
    for name, conf in [("raw (uncalibrated)", c_raw), ("calibrated (selected per fold)", L.confidence_calibrated.to_numpy())]:
        t = rm.reliability_table(conf, 1 - err, 15)
        t.insert(0, "method", name)
        bins.append(t)

    rng = np.random.default_rng(SEED)
    scores = {"uncertainty (validation-selected source)": L.uncertainty.to_numpy(), "uncertainty (raw confidence)": 1 - c_raw,
              "uncertainty (calibrated confidence)": 1 - L.confidence_calibrated.to_numpy(),
              "novelty": L.novelty_v.to_numpy(), "inspection priority score": L.ips.to_numpy(),
              "random order": rng.random(len(L))}
    sel_rows, curves = [], []
    for scope, m in scopes:
        orc = rm.oracle_aurc(err[m])
        for name, s in scores.items():
            a = rm.aurc(s[m], err[m])
            r80, r90 = rm.risk_at_coverage(s[m], err[m], None, 0.8), rm.risk_at_coverage(s[m], err[m], None, 0.9)
            sel_rows.append({"scope": scope, "score": name, "aurc": a, "e_aurc": a - orc, "oracle_aurc": orc,
                             "risk_full_coverage": rm.total_risk(err[m]),
                             "coverage_at_0.8": r80["coverage"], "risk_at_0.8": r80["risk"],
                             "coverage_at_0.9": r90["coverage"], "risk_at_0.9": r90["risk"]})
            if scope == "pooled":
                cv = downsample_curve(rm.risk_coverage(s, err))
                curves.append(cv.assign(score=name))
    # stricter summary: mean of the per-experiment values. Pooled curves also reward ranking whole
    # experiments by difficulty, which a deployment that sees one new experiment at a time cannot use.
    sr = pd.DataFrame(sel_rows)
    per = sr[sr.scope.str.startswith("experiment")]
    for name, g in per.groupby("score", sort=False):
        sel_rows.append({"scope": "mean within experiment", "score": name, "aurc": g.aurc.mean(), "e_aurc": g.e_aurc.mean(),
                         "oracle_aurc": g.oracle_aurc.mean(), "risk_full_coverage": g.risk_full_coverage.mean(),
                         "coverage_at_0.8": g["coverage_at_0.8"].mean(), "risk_at_0.8": g["risk_at_0.8"].mean(),
                         "coverage_at_0.9": g["coverage_at_0.9"].mean(), "risk_at_0.9": g["risk_at_0.9"].mean()})
    pol_rows = []
    for scope, m in scopes:
        acc = (L.state == rp.AUTOMATED).to_numpy()
        s = rm.selective_summary(acc[m], err[m])
        yy, pp = L.label.to_numpy()[m], L.y_pred.to_numpy()[m]
        row = {"scope": scope, **s, "balanced_accuracy_all": rm.balanced_accuracy(yy, pp),
               "balanced_accuracy_accepted": rm.balanced_accuracy(yy[acc[m]], pp[acc[m]])}
        for st in rp.STATES:
            k = (L.state == st).to_numpy() & m
            row[f"share::{st}"] = float(k.sum() / m.sum())
            row[f"error_rate::{st}"] = float(err[k].mean()) if k.any() else float("nan")
        pol_rows.append(row)

    acc_all = (L.state == rp.AUTOMATED).to_numpy()
    boot_policy = cluster_bootstrap(groups, lambda i: rm.total_risk(err[i]) - (err[i][acc_all[i]].mean() if acc_all[i].any() else np.nan))
    u_cal = L.uncertainty.to_numpy()
    boot_aurc = cluster_bootstrap(groups, lambda i: rm.total_risk(err[i]) - rm.aurc(u_cal[i], err[i]))
    ips_all = L.ips.to_numpy()
    boot_ips = cluster_bootstrap(groups, lambda i: rm.total_risk(err[i]) - rm.aurc(ips_all[i], err[i]))
    boot = {"method": f"cluster bootstrap over welding runs, {N_BOOT} resamples, seed {SEED}",
            "risk_reduction_automated_vs_all": {"estimate": float(rm.total_risk(err) - err[acc_all].mean()),
                                                "ci95": [float(np.nanpercentile(boot_policy, 2.5)), float(np.nanpercentile(boot_policy, 97.5))]},
            "aurc_gain_selected_uncertainty_vs_random": {"estimate": float(rm.total_risk(err) - rm.aurc(u_cal, err)),
                                                           "ci95": [float(np.percentile(boot_aurc, 2.5)), float(np.percentile(boot_aurc, 97.5))]},
            "aurc_gain_ips_vs_random": {"estimate": float(rm.total_risk(err) - rm.aurc(ips_all, err)),
                                        "ci95": [float(np.percentile(boot_ips, 2.5)), float(np.percentile(boot_ips, 97.5))]}}

    # ------------------------------------------------------------------ write
    OUT.mkdir(parents=True, exist_ok=True)
    win.to_parquet(OUT / "window_reliability.parquet", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_metrics.csv", index=False)
    pd.concat(bins).to_csv(OUT / "reliability_bins.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "selective_metrics.csv", index=False)
    pd.concat(curves).to_csv(OUT / "risk_coverage_curves.csv", index=False)
    pd.DataFrame(pol_rows).to_csv(OUT / "policy_results.csv", index=False)
    pd.DataFrame(novelty_rows).to_csv(OUT / "novelty_results.csv", index=False)
    (OUT / "fold_policies.json").write_text(json.dumps(fold_info, indent=1, default=float), encoding="utf-8")
    summary = {"model": "46-feature Logistic Regression (existing saved LOEO held-out predictions)",
               "protocol": "nested leave-one-experiment-out; every threshold and calibrator fitted inside the "
                           "training experiments of each outer fold", "seed": SEED,
               "uncertainty_quantile": UNC_QUANTILE, "novelty_quantile": NOVELTY_QUANTILE,
               "target_automated_coverage": TARGET_COVERAGE, "labelled_windows_evaluated": int(len(L)),
               "bootstrap": boot, "runtime_s": round(time.time() - t0, 1)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    if verbose:
        print(json.dumps(summary, indent=1, default=float))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--overwrite", action="store_true")
    run(ap.parse_args().overwrite)


if __name__ == "__main__":
    main()
