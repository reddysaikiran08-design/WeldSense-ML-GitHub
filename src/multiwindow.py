"""Multi-window (20 ms) features and their fair comparison with single-window models (REAL data).

BLOCK CONSTRUCTION (pre-declared, not tuned)
  * A block = BLOCK_ROWS = 10 consecutive CSV rows of the SAME (exp_id, welding_run_id),
    concatenated into 2,000-sample current and voltage signals (20 ms at 100 kHz;
    FFT bin spacing 100,000 / 2,000 = 50 Hz).
  * Blocks are non-overlapping and start at the first row of each run. They never cross a run
    or experiment boundary. Rows of a run must be contiguous in the CSV (verified; otherwise error).
  * The trailing rows of a run that do not fill a whole block (< 10) are dropped and COUNTED
    (by label) in the extraction report. An invalid raw row would end the current block; the
    partial block is dropped and counted, and the row is reported.

BLOCK LABEL STRATEGY (no majority vote)
  label_status = "bad"        all 10 rows labelled 0   -> label 0
                 "good"       all 10 rows labelled 1   -> label 1
                 "unlabelled" all 10 rows labelled -1  -> label -1
                 "mixed"      any other combination (0+1, or labelled + unlabelled) -> label -1
  Mixed blocks have no single ground truth, so they are excluded from supervised fitting and
  scoring exactly like unlabelled blocks, but `label_status` and the per-block counts
  n_bad / n_good / n_unlabelled keep them distinguishable for later semi-supervised work.

FEATURES: the same 46 features as before (14 original statistics + 32 advanced), computed on the
20 ms signals with the existing functions. No new feature types are introduced.

COMPARISON (same LOEO folds/seeds; units = pure labelled blocks):
  row_original_14        single-window model, held-out P(bad) averaged over the block's 10 rows
  row_plus_advanced      same with the 46 single-window features
  block_multiwindow_46   model trained directly on 20 ms block features
  Block decision for row models: mean P(bad) >= 0.5 -> bad (fixed rule, not tuned).

Usage:
    python -m src.multiwindow extract
    python -m src.multiwindow evaluate
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config
from src.advanced_evaluation import (FEATURE_SETS, evaluate_feature_set, load_combined, paired_within_run,
                                     summarise_within_run)
from src.advanced_features import ADVANCED_FEATURE_COLUMNS, compute_advanced_features, nonfinite_rows
from src.evaluation import aggregate, score
from src.extract_advanced_features import row_problems
from src.extract_real_features import (CURRENT_COLS, FEATURE_COLUMNS, VOLTAGE_COLS, _to_numeric,
                                       compute_feature_table, read_header, validate_header)
from src.run_level import run_summary, segment_ids, segment_summary, within_run_discrimination

BLOCK_ROWS = 10
FS = config.REAL_SAMPLE_RATE_HZ
BLOCK_FEATURES = list(FEATURE_COLUMNS) + list(ADVANCED_FEATURE_COLUMNS)          # 46
BLOCK_META = ["block_id", "exp_id", "welding_run_id", "block_in_run", "first_source_row", "n_rows",
              "n_bad", "n_good", "n_unlabelled", "label_status", "label"]
MW_OUTPUT_PATH = config.PROCESSED_DATA_DIR / "real_multiwindow_features.parquet"
MW_RESULTS_DIR = config.RESULTS_DIR / "real_data_multiwindow"


# --------------------------------------------------------------------------- block building
def block_status(n_bad: np.ndarray, n_good: np.ndarray, n_unl: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    status = np.full(len(n_bad), "mixed", dtype=object)
    status[n_bad == w] = "bad"
    status[n_good == w] = "good"
    status[n_unl == w] = "unlabelled"
    label = np.full(len(n_bad), -1, dtype=np.int8)
    label[status == "bad"] = 0
    label[status == "good"] = 1
    return status, label


class BlockBuilder:
    """Streams validated rows (in CSV order) and emits complete blocks of `w` rows of one run."""

    def __init__(self, w: int = BLOCK_ROWS):
        self.w = w
        self.key = None                     # (exp, run) of buffered rows
        self.buf = None                     # dict of arrays
        self.completed: set = set()
        self.dropped = Counter()            # label -> rows dropped (incomplete trailing blocks)
        self.block_counter: Counter = Counter()

    def _close_current(self, completed: bool = True) -> None:
        if self.buf is not None and len(self.buf["src"]):
            self.dropped.update(self.buf["label"].tolist())
        if self.key is not None and completed:
            self.completed.add(self.key)
        self.key, self.buf = None, None

    def break_block(self) -> None:
        """Invalid row: drop the partial block but allow the same run to continue afterwards."""
        if self.buf is not None and len(self.buf["src"]):
            self.dropped.update(self.buf["label"].tolist())
            self.buf = {k: v[:0] for k, v in self.buf.items()}

    def feed(self, src, label, exp, run, cur, vol) -> list[dict]:
        out = []
        n = len(src)
        if n == 0:
            return out
        change = np.r_[0, np.flatnonzero((exp[1:] != exp[:-1]) | (run[1:] != run[:-1])) + 1, n]
        for a, b in zip(change[:-1], change[1:]):
            key = (int(exp[a]), int(run[a]))
            if key != self.key:
                self._close_current()
                if key in self.completed:
                    raise ValueError(f"run {key} is not contiguous in the CSV (reappears at row {src[a]})")
                self.key = key
                self.buf = {"src": src[a:a], "label": label[a:a], "cur": cur[a:a], "vol": vol[a:a]}
            seg = {"src": src[a:b], "label": label[a:b], "cur": cur[a:b], "vol": vol[a:b]}
            self.buf = {k: np.concatenate([self.buf[k], seg[k]]) for k in seg}
            n_full = len(self.buf["src"]) // self.w
            if n_full:
                take = n_full * self.w
                out.append(self._make_blocks({k: v[:take] for k, v in self.buf.items()}, key))
                self.buf = {k: v[take:] for k, v in self.buf.items()}
        return out

    def finish(self) -> None:
        self._close_current()

    def _make_blocks(self, b: dict, key) -> dict:
        w, n_blk = self.w, len(b["src"]) // self.w
        lab = b["label"].reshape(n_blk, w)
        if not (np.diff(b["src"].reshape(n_blk, w), axis=1) == 1).all():
            raise AssertionError("block rows are not consecutive")
        n_bad, n_good, n_unl = (lab == 0).sum(1), (lab == 1).sum(1), (lab == -1).sum(1)
        status, block_label = block_status(n_bad, n_good, n_unl, w)
        start = self.block_counter[key]
        self.block_counter[key] += n_blk
        return {"exp_id": np.full(n_blk, key[0]), "welding_run_id": np.full(n_blk, key[1]),
                "block_in_run": np.arange(start, start + n_blk), "first_source_row": b["src"][::w],
                "n_rows": np.full(n_blk, w), "n_bad": n_bad, "n_good": n_good, "n_unlabelled": n_unl,
                "label_status": status, "label": block_label,
                "cur": b["cur"].reshape(n_blk, -1), "vol": b["vol"].reshape(n_blk, -1)}


def block_features(blocks: dict) -> pd.DataFrame:
    meta = pd.DataFrame({k: blocks[k] for k in BLOCK_META if k != "block_id"})
    feats = pd.concat([compute_feature_table(blocks["cur"], blocks["vol"]),
                       compute_advanced_features(blocks["cur"], blocks["vol"], FS)], axis=1)
    return pd.concat([meta, feats[BLOCK_FEATURES]], axis=1)


SCHEMA = pa.schema(
    [pa.field("block_id", pa.int64()), pa.field("exp_id", pa.int64()), pa.field("welding_run_id", pa.int64()),
     pa.field("block_in_run", pa.int64()), pa.field("first_source_row", pa.int64()), pa.field("n_rows", pa.int64()),
     pa.field("n_bad", pa.int64()), pa.field("n_good", pa.int64()), pa.field("n_unlabelled", pa.int64()),
     pa.field("label_status", pa.string()), pa.field("label", pa.int8())]
    + [pa.field(c, pa.float64()) for c in BLOCK_FEATURES],
    metadata={b"block_rows": str(BLOCK_ROWS).encode(), b"sample_rate_hz": str(FS).encode(),
              b"label_strategy": b"0/1 only if all rows agree; all -1 -> unlabelled; otherwise mixed -> -1",
              b"metadata_columns_not_features": ",".join(BLOCK_META).encode()},
)


def extract(csv_path: Path = config.REAL_CSV_PATH, out_path: Path = MW_OUTPUT_PATH,
            report_path: Path = MW_RESULTS_DIR / "feature_extraction_report.txt", w: int = BLOCK_ROWS,
            chunksize: int = 5000, overwrite: bool = False, verbose: bool = True) -> dict:
    t0 = time.time()
    csv_path, out_path, report_path = map(Path, (csv_path, out_path, report_path))
    for p in (out_path, report_path):
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists; pass --overwrite")
    validate_header(read_header(csv_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()

    bb = BlockBuilder(w)
    rows = n_blocks = 0
    invalid, nonfinite = [], 0
    row_labels, status_counts = Counter(), Counter()
    writer = pq.ParquetWriter(tmp, SCHEMA, compression="snappy")
    ok = False

    def write(parts):
        nonlocal n_blocks, nonfinite
        for p in parts:
            df = block_features(p)
            bad = nonfinite_rows(df[BLOCK_FEATURES])
            if bad.any():                                  # reported, never passed on
                nonfinite += int(bad.sum())
                df = df[~bad]
            df.insert(0, "block_id", np.arange(n_blocks, n_blocks + len(df)))
            n_blocks += len(df)
            status_counts.update(df["label_status"].tolist())
            writer.write_table(pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False))

    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            for ci, chunk in enumerate(pd.read_csv(fh, chunksize=chunksize, low_memory=False), 1):
                num, _ = _to_numeric(chunk)
                reasons = row_problems(num)
                src = np.arange(rows, rows + len(chunk))
                lab = num["label"].to_numpy()
                row_labels.update(lab[[not r for r in reasons]].astype(int).tolist())
                good = np.array([not r for r in reasons])
                exp_a = num["exp_id"].to_numpy()
                run_a = num["welding_run_id"].to_numpy()
                cur_a = num[CURRENT_COLS].to_numpy(np.float64)
                vol_a = num[VOLTAGE_COLS].to_numpy(np.float64)
                # split at invalid rows (each piece after the first starts with one) so no block spans them
                for k, piece in enumerate(np.split(np.arange(len(chunk)), np.flatnonzero(~good))):
                    if k > 0:
                        i = piece[0]
                        invalid.append((int(src[i]), "; ".join(reasons[i])))
                        bb.break_block()
                        piece = piece[1:]
                    if len(piece):
                        write(bb.feed(src[piece], lab[piece].astype(np.int8), exp_a[piece].astype(np.int64),
                                      run_a[piece].astype(np.int64), cur_a[piece], vol_a[piece]))
                rows += len(chunk)
                if verbose:
                    print(f"  chunk {ci:3d}: rows {rows:8,d} | blocks {n_blocks:7,d} | {time.time() - t0:6.1f}s",
                          flush=True)
        bb.finish()
        ok = True
    finally:
        writer.close()
        if not ok and tmp.exists():
            tmp.unlink()
    tmp.replace(out_path)

    s = {"rows": rows, "blocks": n_blocks, "status": dict(status_counts), "dropped": dict(bb.dropped),
         "invalid": invalid, "nonfinite_blocks": nonfinite, "row_labels": dict(row_labels),
         "runs": len(bb.completed), "out_size": out_path.stat().st_size, "runtime": time.time() - t0, "w": w}
    used = n_blocks * w
    L = ["WeldSense-ML — MULTI-WINDOW (BLOCK) FEATURE EXTRACTION REPORT (REAL DATA)",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
         f"Block: {w} consecutive rows of one (exp_id, welding_run_id) = {w * 200} samples = {w * 2} ms; "
         f"FFT bin spacing {FS / (w * 200):.0f} Hz",
         "Blocks never cross run/experiment boundaries; non-overlapping; aligned to run start.",
         "Label strategy: 0/1 only if all rows agree; all -1 -> 'unlabelled'; anything else -> 'mixed' "
         "(label -1, excluded from supervised fit/score; kept with counts). No majority vote.",
         "",
         f"Rows read: {rows:,} | rows in blocks: {used:,} | rows dropped (incomplete trailing blocks): "
         f"{sum(bb.dropped.values()):,}  by label {dict(sorted(bb.dropped.items()))}",
         f"Invalid raw rows: {len(invalid)}" + (f" (first: {invalid[:5]})" if invalid else ""),
         f"Blocks with non-finite features (excluded, counted): {nonfinite}",
         f"Runs: {len(bb.completed)} | blocks written: {n_blocks:,}",
         f"Block label status: {dict(sorted(status_counts.items()))}",
         f"Feature columns: {len(BLOCK_FEATURES)} (same names as single-window features, computed on 20 ms)",
         f"Output: {out_path} ({s['out_size'] / 1024**2:.2f} MiB)",
         f"Runtime: {s['runtime']:.1f} s"]
    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    if verbose:
        print("\n" + "\n".join(L))
    return s


# --------------------------------------------------------------------------- evaluation
def block_window_frame(blocks: pd.DataFrame, model: str, y_pred, p_bad) -> pd.DataFrame:
    """Shape block predictions like held-out window predictions for the run_level functions."""
    b = blocks.reset_index(drop=True)
    return pd.DataFrame({"row": np.arange(len(b)), "model": model, "test_experiment": b["exp_id"].to_numpy(),
                         "exp_id": b["exp_id"].to_numpy(), "welding_run_id": b["welding_run_id"].to_numpy(),
                         "label": b["label"].to_numpy(), "y_pred": np.asarray(y_pred, dtype=np.int8),
                         "p_bad": np.asarray(p_bad, dtype=float), "segment": segment_ids(b)})


def aggregate_rows_to_blocks(blocks: pd.DataFrame, row_win: pd.DataFrame, w: int = BLOCK_ROWS) -> dict:
    """Mean held-out P(bad) of each block's rows; block predicted bad if mean >= 0.5 (fixed rule)."""
    out = {}
    first = blocks["first_source_row"].to_numpy()
    idx = first[:, None] + np.arange(w)[None, :]
    for model, g in row_win.groupby("model", sort=False):
        p = np.full(int(g["row"].max()) + 1, np.nan)
        p[g["row"].to_numpy()] = g["p_bad"].to_numpy()
        pb = p[idx].mean(axis=1)
        if np.isnan(pb).any():
            raise ValueError("missing row predictions for some blocks")
        out[model] = (np.where(pb >= 0.5, 0, 1), pb)
    return out


def score_blocks(win: pd.DataFrame, approach: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lab = win[win["label"] != -1]
    rows = []
    for (model, e), g in lab.groupby(["model", "exp_id"], sort=False):
        rows.append({"approach": approach, "model": model, "test_experiment": e, "n_test_blocks": len(g),
                     **score(g["label"], g["y_pred"])})
    fm = pd.DataFrame(rows)
    agg = aggregate(fm, lab.rename(columns={"label": "y_true"}))
    agg.insert(0, "approach", approach)
    wrd = within_run_discrimination(segment_summary(win), run_summary(win))
    wrd.insert(0, "feature_set", approach)
    return fm, agg, wrd


def evaluate(out_dir: Path = MW_RESULTS_DIR, overwrite: bool = False) -> None:
    t0 = time.time()
    if (out_dir / "evaluation_report.txt").exists() and not overwrite:
        raise FileExistsError(f"{out_dir}/evaluation_report.txt exists; pass --overwrite")
    blocks = pd.read_parquet(MW_OUTPUT_PATH).sort_values("first_source_row").reset_index(drop=True)
    print(f"Loaded {len(blocks):,} blocks")

    fms, aggs, wrds, train_sizes = [], [], [], []
    # 1) row-level models, held-out predictions aggregated to the same blocks
    rows_df = load_combined()
    for approach, cols in (("row_original_14", FEATURE_SETS["original_14"]),
                           ("row_plus_advanced", FEATURE_SETS["original_plus_advanced"])):
        res = evaluate_feature_set(rows_df, cols, label=approach)
        for model, (yp, pb) in aggregate_rows_to_blocks(blocks, res["window_predictions"]).items():
            fm, agg, wrd = score_blocks(block_window_frame(blocks, model, yp, pb), approach)
            fms.append(fm), aggs.append(agg), wrds.append(wrd)
        train_sizes.append(res["fold_metrics"][["feature_set", "model", "test_experiment", "n_train"]])
    # 2) block-level model on 20 ms features (same folds, same model definitions/seeds)
    res = evaluate_feature_set(blocks, BLOCK_FEATURES, label="block_multiwindow_46")
    bw = res["window_predictions"]
    for model, g in bw.groupby("model", sort=False):
        g = g.sort_values("row")
        fm, agg, wrd = score_blocks(block_window_frame(blocks, model, g["y_pred"], g["p_bad"]),
                                    "block_multiwindow_46")
        fms.append(fm), aggs.append(agg), wrds.append(wrd)
    train_sizes.append(res["fold_metrics"][["feature_set", "model", "test_experiment", "n_train"]])

    fm, agg, wrd = (pd.concat(x, ignore_index=True) for x in (fms, aggs, wrds))
    wr_sum = summarise_within_run(wrd)
    paired = pd.concat([paired_within_run(wrd, "row_original_14", new).assign(compared=f"{new} vs row_original_14")
                        for new in ("row_plus_advanced", "block_multiwindow_46")], ignore_index=True)
    trains = pd.concat(train_sizes, ignore_index=True)
    status = pd.crosstab(blocks["exp_id"], blocks["label_status"])

    out_dir.mkdir(parents=True, exist_ok=True)
    fm.to_csv(out_dir / "fold_metrics.csv", index=False)
    agg.to_csv(out_dir / "aggregate_metrics.csv", index=False)
    wrd.to_csv(out_dir / "within_run_discrimination.csv", index=False)
    wr_sum.to_csv(out_dir / "within_run_summary.csv", index=False)
    paired.to_csv(out_dir / "within_run_paired_change.csv", index=False)
    f4 = lambda v: f"{v:.4f}"   # noqa: E731
    L = ["WeldSense-ML — MULTI-WINDOW (20 ms) vs SINGLE-WINDOW (2 ms) MODELS (REAL DATA, LOEO)",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
         "",
         "PROTOCOL",
         "  - Same 4 Leave-One-Experiment-Out folds; same model definitions/seeds; no tuning.",
         "  - Evaluation units: PURE labelled blocks (all 10 rows share label 0 or 1). Mixed and unlabelled",
         "    blocks are excluded from fitting and scoring (kept in the data with label_status).",
         "  - Row-level models: held-out P(bad) averaged over a block's 10 rows; bad if mean >= 0.5.",
         "  - Block model: trained on pure training blocks with 46 features computed on 20 ms signals.",
         "  - Positive class = BAD (0).",
         "",
         "BLOCK LABEL STATUS BY EXPERIMENT",
         status.to_string(),
         "",
         "TRAINING SET SIZES (rows for row models, pure blocks for block model)",
         trains.pivot_table(index=["feature_set", "model"], columns="test_experiment", values="n_train").to_string(),
         "",
         "=" * 78,
         "PRIMARY DIAGNOSTIC — WITHIN-RUN DISCRIMINATION ON BLOCKS (mixed-label runs)",
         "difference = predicted-bad % on bad blocks minus on good blocks of the same run",
         "=" * 78,
         wr_sum.rename(columns={"feature_set": "approach"}).to_string(index=False, float_format=lambda v: f"{v:.2f}"),
         "",
         "Paired change per mixed run vs row_original_14 (exploratory; runs not independent):",
         paired.to_string(index=False, float_format=lambda v: f"{v:.4g}"),
         "",
         "=" * 78,
         "BLOCK-LEVEL CLASSIFICATION (pure labelled blocks; separate from the diagnostic)",
         "=" * 78,
         fm[["approach", "model", "test_experiment", "n_test_blocks", "accuracy", "precision", "recall", "f1",
             "balanced_accuracy"]].to_string(index=False, float_format=f4),
         "",
         agg[["approach", "model", "pooled_accuracy", "pooled_precision", "pooled_recall", "pooled_f1",
              "pooled_balanced_accuracy", "mean_balanced_accuracy", "std_balanced_accuracy"]
             ].to_string(index=False, float_format=f4),
         "",
         "WARNINGS DURING FITTING: " + ("; ".join(res["warnings"]) if res["warnings"] else "none (block model)"),
         "",
         "LIMITATIONS",
         "  - Block size (10 rows) is a single pre-declared choice; other sizes were not explored.",
         "  - Mixed blocks (label boundaries) are excluded, so scoring favours segment interiors.",
         "  - Trailing rows of each run (< 10) are dropped; counts in feature_extraction_report.txt.",
         "  - Block model has ~10x fewer, less redundant training examples than row models.",
         "  - 4 experiments; per-experiment within-run numbers rest on 2-30 mixed runs.",
         "",
         f"Runtime: {time.time() - t0:.1f} s"]
    (out_dir / "evaluation_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-window features and comparison.")
    ap.add_argument("command", choices=["extract", "evaluate"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.command == "extract":
        extract(overwrite=a.overwrite)
    else:
        evaluate(overwrite=a.overwrite)


if __name__ == "__main__":
    main()
