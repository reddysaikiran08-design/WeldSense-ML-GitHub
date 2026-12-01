"""Image branch reliability experiment (fit on VALIDATION only; test split used once for evaluation).

Detector: the existing YOLO11s weights (results/image_detection/runs/yolo11s_bf16_full/weights/best.pt),
unchanged, through the dashboard's own detection call (imgsz 800, confidence floor 0.01, NMS IoU 0.7).

Per image (train embeddings only; validation and test fully):
  candidate detections   raw confidence >= 0.05
  correctness            greedy same-class matching by descending confidence, IoU >= 0.5 (as in
                         src.image_detection.evaluate); a candidate is "correct" if it is matched
  operating point        the existing reported operating point, raw confidence >= 0.25; per-image
                         TP / FP / FN at IoU 0.5 (detections and decisions are never changed)
  embedding              512-d global-average-pooled output of backbone layer 10 (C2PSA)

Calibration (detection-level): what is calibrated is P(candidate detection is correct | raw confidence,
class). Methods identity / temperature / Platt / per-class Platt / isotonic are compared by 5-fold
cross-validated NLL on validation images (grouped by acquisition); the best is refitted on all
validation candidates. Misses (false negatives) are NOT covered by this probability.

Selective prediction (image-level): an image's automated result is its set of detections at the
operating point. Image error e = FP + FN, opportunities n = TP + FP + FN; selective risk = pooled
sum(e) / sum(n) over accepted images (= 1 - critical success index of the accepted set).
Review scores compared: ambiguity mass (calibrated), max single-detection ambiguity, detection count,
novelty, Inspection Priority Score, random order.

Novelty: Mahalanobis (Ledoit-Wolf) on TRAINING embeddings; threshold = 0.99 quantile on validation.
kNN cosine distance (k = 5) is reported as a baseline. PROXY experiment: synthetic corruptions of the
test images (Gaussian blur, Gaussian noise, contrast reduction; 2 severities each). These are not real
welding distribution shifts; they only test whether the score reacts to visibly degraded inputs.

Usage:  python -m src.reliability.image_experiment [--overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import GroupKFold

from src.image_detection import inference as inf
from src.image_detection.config import CLASS_NAMES, PROCESSED_ROOT
from src.image_detection.evaluate import MATCH_IOU, OPERATING_CONF, match, read_labels
from src.reliability import calibration as rc
from src.reliability import image_runtime as ir
from src.reliability import metrics as rm
from src.reliability import novelty as rn
from src.reliability import policy as rp

OUT = inf.RESULTS_DIR.parent / "reliability" / "image"
SEED = 42
UNC_QUANTILE = 0.90
NOVELTY_QUANTILE = 0.99
TARGET_COVERAGE = 0.70
N_BOOT = 1000
W_GRID = (1.0, 0.8, 0.6, 0.4, 0.2)          # candidate IPS uncertainty weights (chosen on validation)
CORRUPTIONS = {
    "gaussian_blur_r2": lambda im, rng: im.filter(ImageFilter.GaussianBlur(2)),
    "gaussian_blur_r4": lambda im, rng: im.filter(ImageFilter.GaussianBlur(4)),
    "gaussian_noise_s15": lambda im, rng: _noise(im, 15, rng),
    "gaussian_noise_s40": lambda im, rng: _noise(im, 40, rng),
    "contrast_x0.5": lambda im, rng: ImageEnhance.Contrast(im).enhance(0.5),
    "contrast_x0.25": lambda im, rng: ImageEnhance.Contrast(im).enhance(0.25),
}


def _noise(im: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    a = np.asarray(im, dtype=np.float64)
    return Image.fromarray(np.clip(a + rng.normal(0, sigma, a.shape), 0, 255).astype(np.uint8))


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- per-image processing
def process(model, man: pd.DataFrame, split: str, corruption: str | None = None, with_labels: bool = True):
    """Detections, candidate correctness, operating-point counts and embeddings for one split."""
    rows, cands, embs = [], [], []
    rng = np.random.default_rng(SEED)
    sub = man[man.split == split].sort_values("stem").reset_index(drop=True)
    for r in sub.itertuples():
        im = inf.read_image(PROCESSED_ROOT / "images" / split / f"{r.stem}.jpg")
        if corruption:
            im = CORRUPTIONS[corruption](im, rng)
        dets, emb = ir.detect_with_embedding(model, im)
        embs.append(emb)
        if not with_labels:
            continue
        gt = read_labels(PROCESSED_ROOT / "labels" / split / f"{r.stem}.txt", im.width, im.height)
        c = dets[dets.confidence >= ir.CAND_CONF].reset_index(drop=True)
        pred = c[["class_id", "x1", "y1", "x2", "y2", "confidence"]].to_numpy(float) if len(c) else np.zeros((0, 6))
        tp_c, _ = match(gt, pred, MATCH_IOU)
        op = pred[pred[:, 5] >= OPERATING_CONF] if len(pred) else pred
        tp_o, hit_o = match(gt, op, MATCH_IOU)
        cands.append(pd.DataFrame({"stem": r.stem, "group": r.group, "class_id": pred[:, 0].astype(int),
                                   "confidence": pred[:, 5], "correct": tp_c.astype(int)}))
        rows.append({"stem": r.stem, "group": r.group, "resolution": r.resolution, "n_gt": len(gt),
                     "n_candidates": len(pred), "n_operating": len(op), "tp": int(tp_o.sum()),
                     "fp": int((~tp_o).sum()), "fn": int((~hit_o).sum()),
                     **{f"fn_{c_}": int(((~hit_o) & (gt[:, 0] == i)).sum()) for i, c_ in enumerate(CLASS_NAMES)},
                     **{f"fp_{c_}": int(((~tp_o) & (op[:, 0] == i)).sum()) for i, c_ in enumerate(CLASS_NAMES)},
                     **{f"gt_{c_}": int((gt[:, 0] == i).sum()) for i, c_ in enumerate(CLASS_NAMES)}})
    E = np.vstack(embs)
    if not with_labels:
        return None, None, E
    return pd.DataFrame(rows), pd.concat(cands, ignore_index=True), E


def image_scores(img: pd.DataFrame, cand: pd.DataFrame, q: np.ndarray, d: np.ndarray) -> pd.DataFrame:
    """Image-level scores. q = calibrated confidence of each candidate row (same order as cand)."""
    c = cand.copy()
    c["q"] = q
    c["amb"] = ir.ambiguity(c.q.to_numpy())
    c["amb_raw"] = ir.ambiguity(c.confidence.to_numpy())
    g = c.groupby("stem")
    out = img.copy()
    out["ambiguity_mass"] = out.stem.map(g.amb.sum()).fillna(0.0)
    out["ambiguity_mass_raw"] = out.stem.map(g.amb_raw.sum()).fillna(0.0)
    out["max_ambiguity"] = out.stem.map(g.amb.max()).fillna(0.0)
    out["n_borderline"] = out.stem.map(g.amb.apply(lambda a: int((a >= ir.BORDERLINE).sum()))).fillna(0).astype(int)
    out["novelty_distance"] = d
    out["errors"] = out.fp + out.fn
    out["opportunities"] = out.tp + out.fp + out.fn
    return out


def group_bootstrap(groups: np.ndarray, fn, n: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    vals = np.empty(n)
    for b in range(n):
        vals[b] = fn(np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]))
    return vals


def ci(v) -> list[float]:
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


# --------------------------------------------------------------------------- experiment
def run(overwrite: bool = False, verbose: bool = True) -> dict:
    if OUT.exists() and any(OUT.iterdir()) and not overwrite:
        raise FileExistsError(f"{OUT} exists; pass --overwrite")
    t0 = time.time()
    weights_hash = sha256(inf.DEFAULT_WEIGHTS)
    model = inf.load_detector()
    man = pd.read_csv(PROCESSED_ROOT / "manifest.csv")
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

    _, _, E_train = process(model, man, "train", with_labels=False)
    log(f"train embeddings {E_train.shape} ({time.time() - t0:.0f}s)")
    img_val, cand_val, E_val = process(model, man, "val")
    img_test, cand_test, E_test = process(model, man, "test")
    log(f"val {len(img_val)} images / {len(cand_val)} candidates; test {len(img_test)} / {len(cand_test)} "
        f"({time.time() - t0:.0f}s)")

    # consistency with the saved one-time test evaluation (operating point 0.25, IoU 0.5)
    saved = pd.read_csv(inf.RESULTS_DIR / "final_test_evaluation" / "test_per_image_matches_conf025.csv")
    mine = img_test.set_index("stem")[["tp", "fp", "fn"]].sort_index()
    theirs = saved.set_index("stem")[["tp", "fp", "fn"]].reindex(mine.index)
    consistency = {"images_compared": int(len(mine)), "identical_images": int((mine == theirs).all(axis=1).sum()),
                   "tp_fp_fn_totals_now": mine.sum().astype(int).to_dict(),
                   "tp_fp_fn_totals_saved": theirs.sum().astype(int).to_dict()}

    # ---------------- calibration (fitted on validation candidates only)
    pv, yv, cv, gv = (cand_val.confidence.to_numpy(), cand_val.correct.to_numpy().astype(float),
                      cand_val.class_id.to_numpy(), cand_val.group.to_numpy())
    best, cal_sel_rows = rc.select_calibrator(pv, yv, gv, cv, methods=rc.METHODS, n_splits=5)
    cals = {m: rc.Calibrator(m).fit(pv, yv, cv) for m in rc.METHODS}
    cal = cals[best]
    # cross-fitted calibrated confidences on validation (used for validation thresholds, never in-sample)
    q_val_cf = np.empty_like(pv)
    for tr_i, te_i in GroupKFold(n_splits=5).split(pv, yv, gv):
        q_val_cf[te_i] = rc.Calibrator(best).fit(pv[tr_i], yv[tr_i], cv[tr_i]).predict(pv[te_i], cv[te_i])
    pt, yt, ct = cand_test.confidence.to_numpy(), cand_test.correct.to_numpy().astype(float), cand_test.class_id.to_numpy()
    cal_rows, bins = [], []
    for m, c_ in cals.items():
        for split, (p, y, k) in {"validation (fit data)": (pv, yv, cv), "test": (pt, yt, ct)}.items():
            q = c_.predict(p, k)
            for scope, mask in [("all candidates (conf >= 0.05)", np.ones(len(p), bool)),
                                ("operating point (raw conf >= 0.25)", p >= OPERATING_CONF)] + \
                               [(f"class: {n}", k == i) for i, n in enumerate(CLASS_NAMES)]:
                if mask.sum() == 0:
                    continue
                cal_rows.append({"split": split, "method": m, "selected": m == best, "scope": scope,
                                 "n": int(mask.sum()), "precision": float(y[mask].mean()),
                                 "mean_q": float(q[mask].mean()), "d_ece": rm.ece(q[mask], y[mask]),
                                 "mce": rm.max_calibration_error(q[mask], y[mask], 15, 20),
                                 "brier": rm.brier(q[mask], y[mask]), "nll": rm.nll(q[mask], y[mask]),
                                 "auroc_correct_vs_incorrect": rm.auroc(q[mask][y[mask] == 1], q[mask][y[mask] == 0])})
            if m in ("identity", best):
                t = rm.reliability_table(q, y, 15)
                t.insert(0, "split", split)
                t.insert(0, "method", "raw confidence" if m == "identity" else f"calibrated ({best})")
                bins.append(t)
    conf_hist = pd.concat([pd.DataFrame({"split": s, "class": [CLASS_NAMES[i] for i in k], "correct": y,
                                         "raw": p, "calibrated": q_})
                           for s, (p, y, k, q_) in {"validation": (pv, yv, cv, q_val_cf), "test": (pt, yt, ct, cal.predict(pt, ct))}.items()])

    # ---------------- novelty (reference = training embeddings, threshold on validation)
    nov = rn.MahalanobisNovelty(NOVELTY_QUANTILE).fit(E_train)
    d_val, d_test = nov.score(E_val), nov.score(E_test)
    nov.set_threshold(d_val)
    knn = rn.KNNNovelty(5).fit(E_train)
    k_val, k_test = knn.score(E_val), knn.score(E_test)
    k_tau = float(np.quantile(k_val, NOVELTY_QUANTILE))

    # ---------------- image-level scores and policy (thresholds from validation)
    S_val = image_scores(img_val, cand_val, q_val_cf, d_val)
    S_test = image_scores(img_test, cand_test, cal.predict(pt, ct), d_test)
    # policy choices on validation only: uncertainty source (calibrated vs raw ambiguity) and IPS weight
    ev, nv = S_val.errors.to_numpy(float), S_val.opportunities.to_numpy(float)
    src_col = {"calibrated": "ambiguity_mass", "raw": "ambiguity_mass_raw"}
    src_aurc = {k: rm.aurc(S_val[c_], ev, nv) for k, c_ in src_col.items()}
    unc_source = min(src_aurc, key=src_aurc.get)
    for S in (S_val, S_test):
        S["uncertainty"] = S[src_col[unc_source]]
    tau_u = float(np.quantile(S_val.uncertainty, UNC_QUANTILE))
    w_aurc = {}
    for w in W_GRID:
        pw = rp.Policy(tau_u=tau_u, tau_d=nov.threshold_, w_u=w, w_d=round(1 - w, 10), target_coverage=TARGET_COVERAGE)
        w_aurc[w] = rm.aurc(rp.ips(S_val.uncertainty, S_val.novelty_distance, pw), ev, nv)
    w_u = min(w_aurc, key=w_aurc.get)
    pol = rp.Policy(tau_u=tau_u, tau_d=nov.threshold_, w_u=w_u, w_d=round(1 - w_u, 10), target_coverage=TARGET_COVERAGE)
    pol.tau_r = rp.fit_review_threshold(S_val.uncertainty, S_val.novelty_distance, pol)
    for S in (S_val, S_test):
        S["ips"] = rp.ips(S.uncertainty, S.novelty_distance, pol)
        S["state"] = rp.states(S.uncertainty, S.novelty_distance, pol)
    log(f"policy: uncertainty {unc_source} (val AURC {src_aurc}), w_u {w_u}, tau_u {tau_u:.3f}, "
        f"tau_d {nov.threshold_:.2f}, tau_r {pol.tau_r:.1f}")
    rng = np.random.default_rng(SEED)
    score_cols = {"ambiguity mass (calibrated)": "ambiguity_mass", "ambiguity mass (raw confidence)": "ambiguity_mass_raw",
                  "max detection ambiguity": "max_ambiguity",
                  "detection count (>= 0.25)": "n_operating", "novelty": "novelty_distance",
                  "inspection priority score": "ips"}
    sel_rows, curves = [], []
    for split, S in {"validation": S_val, "test": S_test}.items():
        e, n = S.errors.to_numpy(float), S.opportunities.to_numpy(float)
        orc = rm.oracle_aurc(e, n)
        sc = {k: S[v].to_numpy(float) for k, v in score_cols.items()}
        sc["random order"] = rng.random(len(S))
        for name, s in sc.items():
            a = rm.aurc(s, e, n)
            r70, r80 = rm.risk_at_coverage(s, e, n, 0.7), rm.risk_at_coverage(s, e, n, 0.8)
            sel_rows.append({"split": split, "score": name, "aurc": a, "e_aurc": a - orc, "oracle_aurc": orc,
                             "risk_full_coverage": rm.total_risk(e, n), "coverage_at_0.7": r70["coverage"],
                             "risk_at_0.7": r70["risk"], "coverage_at_0.8": r80["coverage"], "risk_at_0.8": r80["risk"]})
            curves.append(rm.risk_coverage(s, e, n).assign(score=name, split=split))
    pol_rows = []
    for split, S in {"validation": S_val, "test": S_test}.items():
        for scope, m in [("all", np.ones(len(S), bool)), ("high resolution", (S.resolution == "high").to_numpy()),
                         ("low resolution", (S.resolution == "low").to_numpy())]:
            Sm = S[m]
            acc = (Sm.state == rp.AUTOMATED).to_numpy()
            row = {"split": split, "scope": scope, **rm.selective_summary(acc, Sm.errors, Sm.opportunities)}
            for st in rp.STATES:
                k = (Sm.state == st).to_numpy()
                row[f"share::{st}"] = float(k.mean())
                row[f"risk::{st}"] = rm.total_risk(Sm.errors[k], Sm.opportunities[k]) if Sm.opportunities[k].sum() else float("nan")
            for c_ in CLASS_NAMES:                         # class-specific miss rates, automated vs flagged
                for lab, mm in (("automated", acc), ("flagged", ~acc)):
                    g = Sm[f"gt_{c_}"][mm].sum()
                    row[f"miss_rate_{c_}::{lab}"] = float(Sm[f"fn_{c_}"][mm].sum() / g) if g else float("nan")
            pol_rows.append(row)

    # bootstrap (test, grouped by acquisition group)
    e, n = S_test.errors.to_numpy(float), S_test.opportunities.to_numpy(float)
    acc = (S_test.state == rp.AUTOMATED).to_numpy()
    A = S_test.uncertainty.to_numpy()
    cnt = S_test.n_operating.to_numpy(float)
    gtest = S_test.group.to_numpy()
    b_pol = group_bootstrap(gtest, lambda i: rm.total_risk(e[i], n[i]) - rm.total_risk(e[i][acc[i]], n[i][acc[i]]))
    b_aurc = group_bootstrap(gtest, lambda i: rm.total_risk(e[i], n[i]) - rm.aurc(A[i], e[i], n[i]))
    b_vs_cnt = group_bootstrap(gtest, lambda i: rm.aurc(cnt[i], e[i], n[i]) - rm.aurc(A[i], e[i], n[i]))
    boot = {"method": f"bootstrap over acquisition groups of the test split, {N_BOOT} resamples, seed {SEED}",
            "risk_reduction_automated_vs_all": {"estimate": float(rm.total_risk(e, n) - rm.total_risk(e[acc], n[acc])), "ci95": ci(b_pol)},
            "aurc_gain_selected_uncertainty_vs_random": {"estimate": float(rm.total_risk(e, n) - rm.aurc(A, e, n)), "ci95": ci(b_aurc)},
            "aurc_gain_selected_uncertainty_vs_detection_count": {"estimate": float(rm.aurc(cnt, e, n) - rm.aurc(A, e, n)), "ci95": ci(b_vs_cnt)}}

    # ---------------- novelty proxy: synthetic corruptions of the test images
    prox_rows, prox_scores = [], [pd.DataFrame({"variant": "clean test", "mahalanobis": d_test, "knn_cosine": k_test,
                                                "errors": e, "opportunities": n})]
    prox_rows.append({"variant": "validation (threshold data)", "flag_rate_mahalanobis": float(np.mean(d_val >= nov.threshold_)),
                      "flag_rate_knn": float(np.mean(k_val >= k_tau))})
    prox_rows.append({"variant": "clean test", "flag_rate_mahalanobis": float(np.mean(d_test >= nov.threshold_)),
                      "flag_rate_knn": float(np.mean(k_test >= k_tau)), "auroc_vs_clean_mahalanobis": 0.5,
                      "auroc_vs_clean_knn": 0.5, "detection_risk": rm.total_risk(e, n),
                      "auroc_val_vs_test_mahalanobis": rm.auroc(d_test, d_val)})
    for name in CORRUPTIONS:
        img_c, _, E_c = process(model, man, "test", corruption=name)
        dc, kc = nov.score(E_c), knn.score(E_c)
        ec, nc = (img_c.fp + img_c.fn).to_numpy(float), (img_c.tp + img_c.fp + img_c.fn).to_numpy(float)
        fl = dc >= nov.threshold_
        prox_rows.append({"variant": name, "flag_rate_mahalanobis": float(fl.mean()), "flag_rate_knn": float(np.mean(kc >= k_tau)),
                          "auroc_vs_clean_mahalanobis": rm.auroc(dc, d_test), "auroc_vs_clean_knn": rm.auroc(kc, k_test),
                          "detection_risk": rm.total_risk(ec, nc),
                          "detection_risk_flagged": rm.total_risk(ec[fl], nc[fl]) if nc[fl].sum() else float("nan"),
                          "detection_risk_not_flagged": rm.total_risk(ec[~fl], nc[~fl]) if nc[~fl].sum() else float("nan")})
        prox_scores.append(pd.DataFrame({"variant": name, "mahalanobis": dc, "knn_cosine": kc, "errors": ec, "opportunities": nc}))
        log(f"proxy {name}: flag {fl.mean():.2%} ({time.time() - t0:.0f}s)")

    # ---------------- write
    OUT.mkdir(parents=True, exist_ok=True)
    art = {"artifact_version": ir.ARTIFACT_VERSION, "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
           "weights_sha256": weights_hash, "embed_layer": ir.EMBED_LAYER, "cand_conf": ir.CAND_CONF,
           "calibrator": cal.to_dict(), "novelty": nov.to_dict(), "policy": pol.to_dict(),
           "uncertainty_source": unc_source,
           "fitted_on": "validation split (calibration, thresholds); training split (novelty reference)"}
    joblib.dump(art, OUT / "image_reliability_model.joblib")
    for nm, S in (("validation", S_val), ("test", S_test)):
        S.to_csv(OUT / f"image_scores_{nm}.csv", index=False)
    cand_test.assign(q=cal.predict(pt, ct)).to_csv(OUT / "candidates_test.csv", index=False)
    cand_val.assign(q_crossfitted=q_val_cf).to_csv(OUT / "candidates_validation.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "selective_metrics.csv", index=False)
    pd.concat(curves).to_csv(OUT / "risk_coverage_curves.csv", index=False)
    pd.DataFrame(pol_rows).to_csv(OUT / "policy_results.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_metrics.csv", index=False)
    pd.DataFrame([dict(r, selected=r["method"] == best) for r in cal_sel_rows]).to_csv(
        OUT / "calibration_selection_cv.csv", index=False)
    pd.concat(bins).to_csv(OUT / "reliability_bins.csv", index=False)
    conf_hist.to_csv(OUT / "confidence_distribution.csv", index=False)
    pd.DataFrame(prox_rows).to_csv(OUT / "novelty_proxy_results.csv", index=False)
    pd.concat(prox_scores).to_csv(OUT / "novelty_scores.csv", index=False)
    summary = {"detector": "YOLO11s (existing weights, unchanged)", "weights_sha256": weights_hash,
               "candidate_conf": ir.CAND_CONF, "operating_conf": OPERATING_CONF, "match_iou": MATCH_IOU,
               "calibration_selected": best, "calibration_selection_cv": cal_sel_rows,
               "uncertainty_source": unc_source, "validation_aurc_by_uncertainty_source": src_aurc,
               "validation_aurc_by_w_u": {str(k): v for k, v in w_aurc.items()},
               "policy": pol.to_dict(), "knn_threshold": k_tau, "novelty_shrinkage": nov.shrinkage_,
               "consistency_with_saved_test_evaluation": consistency, "bootstrap": boot,
               "images": {"train_embeddings": int(len(E_train)), "validation": int(len(S_val)), "test": int(len(S_test))},
               "candidates": {"validation": int(len(cand_val)), "test": int(len(cand_test))},
               "runtime_s": round(time.time() - t0, 1)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    log(json.dumps(summary, indent=1, default=float))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--overwrite", action="store_true")
    run(ap.parse_args().overwrite)


if __name__ == "__main__":
    main()
