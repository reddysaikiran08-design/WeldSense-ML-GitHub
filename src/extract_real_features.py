"""Real-data feature extraction for WeldSense-ML.

Streams data/raw/welding_data.csv in chunks (never loads the whole file), validates the
schema, computes 7 statistical features per signal (current and voltage) for every row,
and writes them incrementally to data/processed/real_features.parquet.

Label encoding (real dataset):  -1 = unlabelled, 0 = bad, 1 = good.
Label -1 is preserved as-is; it is never mapped to good or bad.

Output columns (17):
    metadata (3): label, exp_id, welding_run_id   <- NOT model input features
    features (14): current_{mean,std,rms,min,max,peak_to_peak,median}
                   voltage_{mean,std,rms,min,max,peak_to_peak,median}

Invalid-row policy (rows are never dropped silently):
    A row is invalid if any of these holds:
      - label is missing / non-numeric / not one of {-1, 0, 1}
      - exp_id or welding_run_id is missing / non-numeric / not an integer
      - any current or voltage sample is missing, non-numeric or non-finite (inf)
    Invalid rows are NOT written to the Parquet file. Each one is written to
    data/processed/real_features_rejected_rows.csv with its 0-based data-row number,
    metadata and the reason(s), and they are counted in the report.

Standard deviation uses the population formula (ddof=0), like numpy's default.
Features do not depend on the sampling rate (100 kHz), so it is recorded but not used.

Usage (from project root):
    python -m src.extract_real_features
    python -m src.extract_real_features --overwrite --chunksize 5000
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config

N_SAMPLES = config.REAL_SAMPLES_PER_SIGNAL
CURRENT_COLS = [f"I_{i:03d}" for i in range(N_SAMPLES)]
VOLTAGE_COLS = [f"V_{i:03d}" for i in range(N_SAMPLES)]
METADATA_COLS = ["label", "exp_id", "welding_run_id"]
EXPECTED_COLUMNS = METADATA_COLS + CURRENT_COLS + VOLTAGE_COLS          # 403
VALID_LABELS = (-1, 0, 1)

FEATURE_NAMES = ("mean", "std", "rms", "min", "max", "peak_to_peak", "median")
FEATURE_COLUMNS = [f"{ch}_{f}" for ch in ("current", "voltage") for f in FEATURE_NAMES]   # 14
OUTPUT_COLUMNS = METADATA_COLS + FEATURE_COLUMNS                                          # 17

OUTPUT_SCHEMA = pa.schema(
    [pa.field("label", pa.int8()), pa.field("exp_id", pa.int64()), pa.field("welding_run_id", pa.int64())]
    + [pa.field(c, pa.float64()) for c in FEATURE_COLUMNS],
    metadata={
        b"source": b"data/raw/welding_data.csv",
        b"label_encoding": b"-1=unlabelled, 0=bad, 1=good",
        b"sample_rate_hz": str(config.REAL_SAMPLE_RATE_HZ).encode(),
        b"metadata_columns_not_features": b"label,exp_id,welding_run_id",
    },
)


# --------------------------------------------------------------------------- validation
class SchemaError(ValueError):
    pass


def read_header(path: Path) -> list[str]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


def validate_header(columns: list[str]) -> None:
    """Raise SchemaError unless the header is exactly the expected 403 columns in order."""
    cols = [c.strip() for c in columns]
    problems = []
    if len(cols) != len(EXPECTED_COLUMNS):
        problems.append(f"expected {len(EXPECTED_COLUMNS)} columns, found {len(cols)}")
    dupes = sorted(c for c, n in Counter(cols).items() if n > 1)
    if dupes:
        problems.append(f"duplicate column names: {dupes[:10]}")
    missing = [c for c in EXPECTED_COLUMNS if c not in cols]
    extra = [c for c in cols if c not in EXPECTED_COLUMNS]
    if missing:
        problems.append(f"missing columns: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    if extra:
        problems.append(f"unexpected columns: {extra[:10]}{' ...' if len(extra) > 10 else ''}")
    if not problems and cols != EXPECTED_COLUMNS:
        first_bad = next(i for i, (a, b) in enumerate(zip(cols, EXPECTED_COLUMNS)) if a != b)
        problems.append(f"column order differs from expected at position {first_bad}: "
                        f"found '{cols[first_bad]}', expected '{EXPECTED_COLUMNS[first_bad]}' "
                        "(expected label, exp_id, welding_run_id, I_000..I_199, V_000..V_199)")
    if problems:
        raise SchemaError("; ".join(problems))


# --------------------------------------------------------------------------- features
def compute_signal_features(x: np.ndarray) -> dict[str, np.ndarray]:
    """7 features per row of a 2-D array (rows = windows, cols = samples)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    mn, mx = x.min(axis=1), x.max(axis=1)
    return {
        "mean": x.mean(axis=1),
        "std": x.std(axis=1),                     # population std (ddof=0)
        "rms": np.sqrt(np.mean(x * x, axis=1)),
        "min": mn,
        "max": mx,
        "peak_to_peak": mx - mn,
        "median": np.median(x, axis=1),
    }


def compute_feature_table(current: np.ndarray, voltage: np.ndarray) -> pd.DataFrame:
    out = {}
    for ch, arr in (("current", current), ("voltage", voltage)):
        for name, vals in compute_signal_features(arr).items():
            out[f"{ch}_{name}"] = vals
    return pd.DataFrame(out, columns=FEATURE_COLUMNS)


# --------------------------------------------------------------------------- chunk processing
def _to_numeric(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coerce to numeric. Returns (numeric frame, mask of cells that were present but non-numeric)."""
    obj_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not obj_cols:
        return df, pd.DataFrame(False, index=df.index, columns=[])
    num = df.copy()
    num[obj_cols] = df[obj_cols].apply(pd.to_numeric, errors="coerce")
    non_numeric = num[obj_cols].isna() & df[obj_cols].notna()
    return num, non_numeric


def process_chunk(chunk: pd.DataFrame, start_row: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Validate + featurise one chunk. Returns (valid features, rejected rows, chunk stats)."""
    n = len(chunk)
    num, non_numeric = _to_numeric(chunk)
    row_no = np.arange(start_row, start_row + n)

    cur = num[CURRENT_COLS].to_numpy(dtype=np.float64)
    vol = num[VOLTAGE_COLS].to_numpy(dtype=np.float64)
    meta = num[METADATA_COLS].to_numpy(dtype=np.float64)

    stats = {
        "missing_cells": {c: int(v) for c, v in chunk.isna().sum().items() if v},
        "non_numeric_cells": {c: int(v) for c, v in non_numeric.sum().items() if v},
        "nonfinite_signal_cells": {
            "current": int(np.isinf(cur).sum()),
            "voltage": int(np.isinf(vol).sum()),
        },
    }

    reasons = [[] for _ in range(n)]

    def flag(mask, reason):
        for i in np.flatnonzero(mask):
            reasons[i].append(reason)

    label, exp_id, run_id = meta[:, 0], meta[:, 1], meta[:, 2]
    flag(np.isnan(label), "label missing/non-numeric")
    flag(~np.isnan(label) & ~np.isin(label, VALID_LABELS), "label not in {-1,0,1}")
    for name, col in (("exp_id", exp_id), ("welding_run_id", run_id)):
        flag(~np.isfinite(col), f"{name} missing/non-numeric")
        flag(np.isfinite(col) & (col != np.round(col)), f"{name} not an integer")
    flag(np.isnan(cur).any(axis=1), "current sample missing/non-numeric")
    flag(np.isinf(cur).any(axis=1), "current sample non-finite (inf)")
    flag(np.isnan(vol).any(axis=1), "voltage sample missing/non-numeric")
    flag(np.isinf(vol).any(axis=1), "voltage sample non-finite (inf)")

    bad = np.array([bool(r) for r in reasons], dtype=bool)
    good = ~bad

    feats = compute_feature_table(cur[good], vol[good])
    feats.insert(0, "welding_run_id", run_id[good].astype(np.int64))
    feats.insert(0, "exp_id", exp_id[good].astype(np.int64))
    feats.insert(0, "label", label[good].astype(np.int8))

    rejected = pd.DataFrame({
        "data_row": row_no[bad],                          # 0-based, excluding header
        "label": chunk["label"].to_numpy()[bad],
        "exp_id": chunk["exp_id"].to_numpy()[bad],
        "welding_run_id": chunk["welding_run_id"].to_numpy()[bad],
        "reasons": ["; ".join(reasons[i]) for i in np.flatnonzero(bad)],
    })
    return feats, rejected, stats


# --------------------------------------------------------------------------- driver
def _merge_counts(total: dict, part: dict) -> None:
    for k, v in part.items():
        total[k] = total.get(k, 0) + v


def extract(
    csv_path: Path = config.REAL_CSV_PATH,
    out_path: Path = config.REAL_FEATURES_PATH,
    report_path: Path = config.REAL_EXTRACTION_REPORT_PATH,
    rejects_path: Path = config.REAL_REJECTED_ROWS_PATH,
    chunksize: int = 5000,
    overwrite: bool = False,
    max_rows: int | None = None,
    verbose: bool = True,
) -> dict:
    t0 = time.time()
    csv_path, out_path = Path(csv_path), Path(out_path)
    report_path, rejects_path = Path(report_path), Path(rejects_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")
    if csv_path.resolve() in {out_path.resolve(), report_path.resolve(), rejects_path.resolve()}:
        raise ValueError("Output paths must differ from the input CSV")
    for p in (out_path, report_path):
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} already exists; pass --overwrite to replace it")

    header = read_header(csv_path)
    validate_header(header)
    if verbose:
        print(f"[ok] Header validated: {len(header)} columns in expected order "
              f"(label, exp_id, welding_run_id, I_000..I_199, V_000..V_199)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(out_path.name + ".tmp")
    tmp_rej = rejects_path.with_name(rejects_path.name + ".tmp")
    for p in (tmp_out, tmp_rej):
        if p.exists():
            p.unlink()

    total_rows = valid_rows = rejected_rows = 0
    label_counts: Counter = Counter()
    exp_ids: set = set()
    exp_runs: set = set()
    missing_cells: dict = {}
    non_numeric_cells: dict = {}
    nonfinite = {"current": 0, "voltage": 0}
    reason_counts: Counter = Counter()
    errors: list[str] = []
    n_chunks = 0
    file_size = csv_path.stat().st_size

    writer = None
    try:
        writer = pq.ParquetWriter(tmp_out, OUTPUT_SCHEMA, compression="snappy")
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:          # read-only
            reader = pd.read_csv(fh, chunksize=chunksize, nrows=max_rows, low_memory=False)
            for chunk in reader:
                n_chunks += 1
                feats, rejected, stats = process_chunk(chunk, start_row=total_rows)
                total_rows += len(chunk)

                writer.write_table(pa.Table.from_pandas(feats, schema=OUTPUT_SCHEMA, preserve_index=False))
                valid_rows += len(feats)

                if len(rejected):
                    rejected.to_csv(tmp_rej, mode="a", header=not tmp_rej.exists(), index=False)
                    rejected_rows += len(rejected)
                    for r in rejected["reasons"]:
                        reason_counts.update(r.split("; "))

                label_counts.update(feats["label"].tolist())
                exp_ids.update(feats["exp_id"].unique().tolist())
                exp_runs.update(zip(feats["exp_id"].tolist(), feats["welding_run_id"].tolist()))
                _merge_counts(missing_cells, stats["missing_cells"])
                _merge_counts(non_numeric_cells, stats["non_numeric_cells"])
                _merge_counts(nonfinite, stats["nonfinite_signal_cells"])

                if verbose:
                    pct = min(fh.tell() / file_size, 1.0) if not max_rows else total_rows / max_rows
                    print(f"  chunk {n_chunks:4d}: rows {len(chunk):5d} | valid {len(feats):5d} | "
                          f"rejected {len(rejected):3d} | total {total_rows:8,d} | ~{pct:6.1%} | "
                          f"{time.time() - t0:6.1f}s", flush=True)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if writer is not None:
            writer.close()
        if errors:
            for p in (tmp_out, tmp_rej):
                if p.exists():
                    p.unlink()

    tmp_out.replace(out_path)
    if tmp_rej.exists():
        tmp_rej.replace(rejects_path)
    elif rejects_path.exists() and overwrite:
        rejects_path.unlink()          # stale rejects from an earlier run

    # verify what was written
    pf = pq.ParquetFile(out_path)
    written_rows = pf.metadata.num_rows
    written_cols = pf.schema_arrow.names
    if written_rows != valid_rows:
        errors.append(f"Parquet row count {written_rows} != valid rows {valid_rows}")
    if written_cols != OUTPUT_COLUMNS:
        errors.append(f"Parquet columns mismatch: {written_cols}")
    if valid_rows + rejected_rows != total_rows:
        errors.append("valid + rejected != total rows")

    summary = {
        "csv_path": str(csv_path),
        "csv_size": file_size,
        "out_path": str(out_path),
        "out_size": out_path.stat().st_size,
        "rejects_path": str(rejects_path) if rejected_rows else None,
        "chunksize": chunksize,
        "n_chunks": n_chunks,
        "max_rows": max_rows,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "rejected_rows": rejected_rows,
        "reason_counts": dict(reason_counts),
        "label_counts": {lv: int(label_counts.get(lv, 0)) for lv in VALID_LABELS},
        "n_experiments": len(exp_ids),
        "experiments": sorted(exp_ids),
        "n_exp_runs": len(exp_runs),
        "missing_cells": missing_cells,
        "non_numeric_cells": non_numeric_cells,
        "nonfinite_signal_cells": nonfinite,
        "written_rows": written_rows,
        "written_columns": written_cols,
        "errors": errors,
        "runtime_s": time.time() - t0,
    }
    report = format_report(summary)
    report_path.write_text(report, encoding="utf-8")
    if verbose:
        print("\n" + report)
        print(f"Report saved to {report_path}")
    return summary


def format_report(s: dict) -> str:
    total = max(s["total_rows"], 1)
    lc = s["label_counts"]
    n_feat = len([c for c in s["written_columns"] if c not in METADATA_COLS])
    L = [
        "WeldSense-ML — REAL DATA FEATURE EXTRACTION REPORT",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "Source: REAL welding dataset (not synthetic). No models were trained.",
        "",
        f"Input CSV:          {s['csv_path']}",
        f"Input size:         {s['csv_size']:,} bytes ({s['csv_size'] / 1024**3:.2f} GiB)",
        f"Read mode:          pandas chunked, chunksize={s['chunksize']:,}, {s['n_chunks']} chunks"
        + (f", LIMITED to first {s['max_rows']:,} rows" if s["max_rows"] else " (entire file streamed)"),
        "Header validation:  PASSED (403 columns: label, exp_id, welding_run_id, I_000..I_199, V_000..V_199)",
        f"Sampling frequency: {config.REAL_SAMPLE_RATE_HZ:,} Hz (200 samples = 2 ms per row); "
        "not used by these features",
        "",
        "ROWS",
        f"  Total rows processed:   {s['total_rows']:,}",
        f"  Rows written (valid):   {s['valid_rows']:,}",
        f"  Rows rejected/dropped:  {s['rejected_rows']:,}",
    ]
    if s["rejected_rows"]:
        L.append(f"  Rejected rows file:     {s['rejects_path']}")
        for r, n in sorted(s["reason_counts"].items()):
            L.append(f"    {r}: {n:,}")
    L += [
        "  Policy: invalid rows (bad label/IDs, missing/non-numeric/inf samples) are excluded from the",
        "  Parquet file and listed with reasons in the rejected-rows CSV. Nothing is dropped silently.",
        "",
        "LABELS (valid rows; -1 preserved as unlabelled, never mapped to good/bad)",
        f"  -1 (unlabelled): {lc[-1]:>10,}  ({lc[-1] / total:6.2%})",
        f"   0 (bad):        {lc[0]:>10,}  ({lc[0] / total:6.2%})",
        f"   1 (good):       {lc[1]:>10,}  ({lc[1] / total:6.2%})",
        f"  Labelled rows (0 or 1): {lc[0] + lc[1]:,}",
        "",
        "DATA QUALITY",
        f"  Missing cells (all columns):        {sum(s['missing_cells'].values()):,}",
        f"  Non-numeric cells (all columns):    {sum(s['non_numeric_cells'].values()):,}",
        f"  Non-finite (inf) current samples:   {s['nonfinite_signal_cells']['current']:,}",
        f"  Non-finite (inf) voltage samples:   {s['nonfinite_signal_cells']['voltage']:,}",
    ]
    if s["missing_cells"]:
        L.append(f"  Missing by column (first 20): {dict(list(s['missing_cells'].items())[:20])}")
    if s["non_numeric_cells"]:
        L.append(f"  Non-numeric by column (first 20): {dict(list(s['non_numeric_cells'].items())[:20])}")
    L += [
        "",
        "GROUPS",
        f"  Unique experiments (exp_id):                    {s['n_experiments']}  {s['experiments']}",
        f"  Unique welding runs (exp_id, welding_run_id):   {s['n_exp_runs']:,}",
        "",
        "OUTPUT",
        f"  Parquet file:     {s['out_path']}",
        f"  Parquet size:     {s['out_size']:,} bytes ({s['out_size'] / 1024**2:.2f} MiB)",
        f"  Rows in Parquet:  {s['written_rows']:,}",
        f"  Columns:          {len(s['written_columns'])} = 3 metadata + {n_feat} feature columns",
        "  Metadata (NOT model inputs): label, exp_id, welding_run_id",
        f"  Feature columns:  {', '.join(FEATURE_COLUMNS)}",
        "  std = population standard deviation (ddof=0)",
        "",
        "ERRORS",
        "  " + ("\n  ".join(s["errors"]) if s["errors"] else "none"),
        "",
        f"Runtime: {s['runtime_s']:.1f} s",
    ]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract real-data welding features to Parquet (chunked).")
    ap.add_argument("--input", type=Path, default=config.REAL_CSV_PATH)
    ap.add_argument("--output", type=Path, default=config.REAL_FEATURES_PATH)
    ap.add_argument("--report", type=Path, default=config.REAL_EXTRACTION_REPORT_PATH)
    ap.add_argument("--rejects", type=Path, default=config.REAL_REJECTED_ROWS_PATH)
    ap.add_argument("--chunksize", type=int, default=5000)
    ap.add_argument("--max-rows", type=int, default=None, help="process only the first N rows (for testing)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing output/report files")
    a = ap.parse_args()
    extract(a.input, a.output, a.report, a.rejects, a.chunksize, a.overwrite, a.max_rows)


if __name__ == "__main__":
    main()
