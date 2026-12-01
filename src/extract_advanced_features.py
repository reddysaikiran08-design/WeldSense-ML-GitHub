"""Chunked extraction of ADVANCED features from the raw real CSV.

Reads data/raw/welding_data.csv with pandas chunks (never the whole file), validates the
403-column schema (same validation as src.extract_real_features), computes the 32 features
from src.advanced_features for every row and writes them incrementally to
data/processed/real_advanced_features.parquet.

Output columns: source_row, label, exp_id, welding_run_id (metadata; NOT model inputs)
                + 32 advanced feature columns.
`source_row` is the 0-based data-row number in the CSV, so the file can be joined exactly to
data/processed/real_features.parquet (whose rows are in the same CSV order).
Label -1 is preserved as unlabelled.

Invalid-row policy (never silent): rows with an invalid label/IDs or missing/non-numeric/inf
samples, or whose computed features are non-finite, are excluded from the Parquet and listed
with reasons in data/processed/real_advanced_features_rejected_rows.csv; counts are reported.

Usage:
    python -m src.extract_advanced_features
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
from src.advanced_features import (ADVANCED_FEATURE_COLUMNS, BANDS_HZ, FS, I_MIN_FOR_RATIO,
                                   PEAK_PROMINENCE_FRACTION, compute_advanced_features, nonfinite_rows)
from src.extract_real_features import (CURRENT_COLS, METADATA_COLS, VALID_LABELS, VOLTAGE_COLS, _to_numeric,
                                       read_header, validate_header)

ADV_OUTPUT_PATH = config.PROCESSED_DATA_DIR / "real_advanced_features.parquet"
ADV_REJECTS_PATH = config.PROCESSED_DATA_DIR / "real_advanced_features_rejected_rows.csv"
ADV_RESULTS_DIR = config.RESULTS_DIR / "real_data_advanced_features"
ADV_REPORT_PATH = ADV_RESULTS_DIR / "feature_extraction_report.txt"

OUTPUT_COLUMNS = ["source_row"] + METADATA_COLS + ADVANCED_FEATURE_COLUMNS
SCHEMA = pa.schema(
    [pa.field("source_row", pa.int64()), pa.field("label", pa.int8()), pa.field("exp_id", pa.int64()),
     pa.field("welding_run_id", pa.int64())]
    + [pa.field(c, pa.float64()) for c in ADVANCED_FEATURE_COLUMNS],
    metadata={b"label_encoding": b"-1=unlabelled, 0=bad, 1=good",
              b"sample_rate_hz": str(FS).encode(),
              b"metadata_columns_not_features": b"source_row,label,exp_id,welding_run_id"},
)


def row_problems(num: pd.DataFrame) -> list[list[str]]:
    """Same validity rules as src.extract_real_features."""
    cur = num[CURRENT_COLS].to_numpy(dtype=np.float64)
    vol = num[VOLTAGE_COLS].to_numpy(dtype=np.float64)
    meta = num[METADATA_COLS].to_numpy(dtype=np.float64)
    reasons = [[] for _ in range(len(num))]

    def flag(mask, reason):
        for i in np.flatnonzero(mask):
            reasons[i].append(reason)

    label = meta[:, 0]
    flag(np.isnan(label), "label missing/non-numeric")
    flag(~np.isnan(label) & ~np.isin(label, VALID_LABELS), "label not in {-1,0,1}")
    for j, name in ((1, "exp_id"), (2, "welding_run_id")):
        col = meta[:, j]
        flag(~np.isfinite(col), f"{name} missing/non-numeric")
        flag(np.isfinite(col) & (col != np.round(col)), f"{name} not an integer")
    flag(~np.isfinite(cur).all(axis=1), "current sample missing/non-numeric/inf")
    flag(~np.isfinite(vol).all(axis=1), "voltage sample missing/non-numeric/inf")
    return reasons


def process_chunk(chunk: pd.DataFrame, start_row: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    num, _ = _to_numeric(chunk)
    reasons = row_problems(num)
    ok = np.array([not r for r in reasons])
    cur = num[CURRENT_COLS].to_numpy(dtype=np.float64)[ok]
    vol = num[VOLTAGE_COLS].to_numpy(dtype=np.float64)[ok]
    feats = compute_advanced_features(cur, vol)
    bad_feat = nonfinite_rows(feats)
    ok_idx = np.flatnonzero(ok)
    for i in ok_idx[bad_feat]:
        reasons[i].append("computed feature non-finite")
    keep = ok_idx[~bad_feat]
    feats = feats[~bad_feat].reset_index(drop=True)

    rows = np.arange(start_row, start_row + len(chunk))
    meta = num[METADATA_COLS].to_numpy(dtype=np.float64)[keep]
    feats.insert(0, "welding_run_id", meta[:, 2].astype(np.int64))
    feats.insert(0, "exp_id", meta[:, 1].astype(np.int64))
    feats.insert(0, "label", meta[:, 0].astype(np.int8))
    feats.insert(0, "source_row", rows[keep])

    bad = np.array([bool(r) for r in reasons])
    rejected = pd.DataFrame({"data_row": rows[bad],
                             "label": chunk["label"].to_numpy()[bad],
                             "exp_id": chunk["exp_id"].to_numpy()[bad],
                             "welding_run_id": chunk["welding_run_id"].to_numpy()[bad],
                             "reasons": ["; ".join(reasons[i]) for i in np.flatnonzero(bad)]})
    return feats, rejected


def extract(csv_path: Path = config.REAL_CSV_PATH, out_path: Path = ADV_OUTPUT_PATH,
            report_path: Path = ADV_REPORT_PATH, rejects_path: Path = ADV_REJECTS_PATH,
            chunksize: int = 5000, overwrite: bool = False, max_rows: int | None = None,
            verbose: bool = True) -> dict:
    t0 = time.time()
    csv_path, out_path, report_path, rejects_path = map(Path, (csv_path, out_path, report_path, rejects_path))
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    if csv_path.resolve() in {out_path.resolve(), report_path.resolve(), rejects_path.resolve()}:
        raise ValueError("output paths must differ from the input CSV")
    for p in (out_path, report_path):
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} already exists; pass --overwrite")
    validate_header(read_header(csv_path))
    if verbose:
        print("[ok] Header validated (403 columns, expected order)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(out_path.name + ".tmp")
    tmp_rej = rejects_path.with_name(rejects_path.name + ".tmp")
    for p in (tmp_out, tmp_rej):
        if p.exists():
            p.unlink()

    total = valid = rejected_n = chunks = 0
    labels, reasons = Counter(), Counter()
    exps, exp_runs = set(), set()
    size = csv_path.stat().st_size
    writer = pq.ParquetWriter(tmp_out, SCHEMA, compression="snappy")
    ok = False
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:     # read-only
            for chunk in pd.read_csv(fh, chunksize=chunksize, nrows=max_rows, low_memory=False):
                chunks += 1
                feats, rej = process_chunk(chunk, total)
                total += len(chunk)
                writer.write_table(pa.Table.from_pandas(feats, schema=SCHEMA, preserve_index=False))
                valid += len(feats)
                if len(rej):
                    rej.to_csv(tmp_rej, mode="a", header=not tmp_rej.exists(), index=False)
                    rejected_n += len(rej)
                    for r in rej["reasons"]:
                        reasons.update(r.split("; "))
                labels.update(feats["label"].tolist())
                exps.update(feats["exp_id"].unique().tolist())
                exp_runs.update(zip(feats["exp_id"], feats["welding_run_id"]))
                if verbose:
                    pct = fh.tell() / size if not max_rows else total / max_rows
                    print(f"  chunk {chunks:4d}: rows {len(chunk):5d} | valid {len(feats):5d} | rejected {len(rej):3d} "
                          f"| total {total:8,d} | ~{min(pct, 1):6.1%} | {time.time() - t0:6.1f}s", flush=True)
        ok = True
    finally:
        writer.close()
        if not ok:
            for p in (tmp_out, tmp_rej):
                if p.exists():
                    p.unlink()
    tmp_out.replace(out_path)
    if tmp_rej.exists():
        tmp_rej.replace(rejects_path)

    # verify + describe what was written
    written = pd.read_parquet(out_path)
    errors = []
    if len(written) != valid:
        errors.append(f"row count mismatch {len(written)} != {valid}")
    if list(written.columns) != OUTPUT_COLUMNS:
        errors.append("column mismatch")
    if valid + rejected_n != total:
        errors.append("valid + rejected != total")
    n_nonfinite = int((~np.isfinite(written[ADVANCED_FEATURE_COLUMNS].to_numpy())).sum())
    if n_nonfinite:
        errors.append(f"{n_nonfinite} non-finite feature cells in output")
    desc = written[ADVANCED_FEATURE_COLUMNS].describe(percentiles=[0.01, 0.5, 0.99]).T
    fallback = {
        "constant current windows (freq features = 0)": int((written["current_spectral_entropy"] == 0).sum()),
        "constant voltage windows (freq features = 0)": int((written["voltage_spectral_entropy"] == 0).sum()),
        "windows with no sample I >= 5 A (ratio = 0)": int((written["vi_ratio_valid_fraction"] == 0).sum()),
        "windows with some samples I < 5 A": int((written["vi_ratio_valid_fraction"] < 1).sum()),
    }
    s = {"total": total, "valid": valid, "rejected": rejected_n, "reasons": dict(reasons),
         "labels": {k: int(labels.get(k, 0)) for k in VALID_LABELS}, "n_exps": len(exps),
         "n_exp_runs": len(exp_runs), "out_path": str(out_path), "out_size": out_path.stat().st_size,
         "chunks": chunks, "chunksize": chunksize, "max_rows": max_rows, "errors": errors,
         "nonfinite_cells": n_nonfinite, "fallback": fallback, "runtime": time.time() - t0,
         "rejects_path": str(rejects_path) if rejected_n else None}
    report_path.write_text(format_report(s, desc), encoding="utf-8")
    if verbose:
        print("\n" + report_path.read_text(encoding="utf-8"))
    return s


def format_report(s: dict, desc: pd.DataFrame) -> str:
    lc = s["labels"]
    L = ["WeldSense-ML — ADVANCED FEATURE EXTRACTION REPORT (REAL DATA)",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
         "No models were trained by this step. Original 14-feature file was not modified.",
         "",
         f"Read mode: pandas chunked, chunksize={s['chunksize']:,}, {s['chunks']} chunks"
         + (f", LIMITED to first {s['max_rows']:,} rows" if s["max_rows"] else " (entire file streamed)"),
         "Header validation: PASSED",
         f"Sampling rate: {FS:,} Hz | window: 200 samples = 2 ms | FFT bin spacing: {FS / 200:.0f} Hz "
         "(101 one-sided bins, 0..50 kHz)",
         f"Bands (Hz, (lo, hi]): {BANDS_HZ}",
         f"Peak rule: scipy find_peaks, prominence >= {PEAK_PROMINENCE_FRACTION:.0%} of window peak-to-peak",
         f"V/I safe division: only samples with I >= {I_MIN_FOR_RATIO} A; none -> ratio features 0, "
         "valid_fraction 0",
         "",
         f"Total rows processed: {s['total']:,}",
         f"Rows written:         {s['valid']:,}",
         f"Rows rejected:        {s['rejected']:,}" + (f"  -> {s['rejects_path']}" if s["rejects_path"] else ""),
         *[f"    {k}: {v:,}" for k, v in s["reasons"].items()],
         f"Labels: -1 (unlabelled) {lc[-1]:,} | 0 (bad) {lc[0]:,} | 1 (good) {lc[1]:,}",
         f"Unique experiments: {s['n_exps']} | unique (exp_id, welding_run_id): {s['n_exp_runs']}",
         f"Advanced feature columns: {len(ADVANCED_FEATURE_COLUMNS)}  (+ 4 metadata: source_row, label, exp_id, "
         "welding_run_id — not model inputs)",
         f"Non-finite feature cells in output: {s['nonfinite_cells']}",
         "",
         "FALLBACK USAGE (documented conventions, counted so they are not hidden)",
         *[f"  {k}: {v:,}" for k, v in s["fallback"].items()],
         "",
         f"Output: {s['out_path']}",
         f"Output size: {s['out_size']:,} bytes ({s['out_size'] / 1024**2:.2f} MiB)",
         "",
         "FEATURE SUMMARY",
         desc.to_string(float_format=lambda v: f"{v:.5g}"),
         "",
         "ERRORS: " + ("; ".join(s["errors"]) if s["errors"] else "none"),
         f"Runtime: {s['runtime']:.1f} s"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract advanced waveform features (chunked).")
    ap.add_argument("--input", type=Path, default=config.REAL_CSV_PATH)
    ap.add_argument("--output", type=Path, default=ADV_OUTPUT_PATH)
    ap.add_argument("--report", type=Path, default=ADV_REPORT_PATH)
    ap.add_argument("--rejects", type=Path, default=ADV_REJECTS_PATH)
    ap.add_argument("--chunksize", type=int, default=5000)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    extract(a.input, a.output, a.report, a.rejects, a.chunksize, a.overwrite, a.max_rows)


if __name__ == "__main__":
    main()
