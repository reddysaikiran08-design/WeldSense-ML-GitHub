"""Read-only audit of the real welding dataset (data/raw/welding_data.csv).

Never loads the full file: it reads
  (A) the first HEAD_ROWS rows in chunks (pandas chunksize), and
  (B) POS_SAMPLES single lines taken at evenly spaced byte offsets across the whole file,
      so the audit is not biased toward the first experiment.
The CSV is opened read-only and never modified. No models are trained.

Usage (from project root):
    python -m src.audit_dataset
"""

from __future__ import annotations

import csv
import io
import re
import time
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

from src import config

CSV_PATH = config.RAW_DATA_DIR / "welding_data.csv"
REPORT_PATH = config.RESULTS_DIR / "dataset_audit.txt"

HEAD_ROWS = 20_000
CHUNK_SIZE = 5_000
POS_SAMPLES = 2_000
EXPECTED_LABELS = {-1, 0, 1}


# --------------------------------------------------------------------------- schema
def read_header(path) -> list[str]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


def classify_columns(cols: list[str]) -> dict:
    """Detect roles from the actual header instead of assuming a schema."""
    lower = {c: c.strip().lower() for c in cols}

    def find(patterns):
        return [c for c in cols if any(re.fullmatch(p, lower[c]) for p in patterns)]

    label = find([r"label", r"labels", r"target", r"quality", r"class", r"y"])
    exp = find([r"exp_?id", r"experiment(_?id)?"])
    run = find([r"(welding_)?run_?id", r"weld_?id"])
    cur = [c for c in cols if re.fullmatch(r"(i|current)_?\d+", lower[c])]
    vol = [c for c in cols if re.fullmatch(r"(v|voltage)_?\d+", lower[c])]
    known = set(label + exp + run + cur + vol)
    return {"label": label, "exp_id": exp, "run_id": run, "current": cur, "voltage": vol,
            "other": [c for c in cols if c not in known]}


def index_gaps(cols: list[str]) -> tuple[list[int], list[int]]:
    """Return (missing indices, duplicated indices) of numbered signal columns."""
    idx = [int(re.search(r"(\d+)$", c).group(1)) for c in cols]
    counts = Counter(idx)
    missing = sorted(set(range(min(idx), max(idx) + 1)) - set(idx)) if idx else []
    return missing, sorted(i for i, n in counts.items() if n > 1)


# --------------------------------------------------------------------------- sampling
def positional_sample(path, header_line: str, n: int) -> tuple[pd.DataFrame, float]:
    """Read n complete lines at evenly spaced byte offsets (skips the partial line at each offset).
    Returns (sample DataFrame, mean raw line length in bytes)."""
    size = path.stat().st_size
    lines, lengths, seen = [], [], set()
    with open(path, "rb") as f:
        start = len(header_line.encode("utf-8")) + 1
        for off in np.linspace(start, size - 1, n, dtype=np.int64):
            f.seek(int(off))
            f.readline()                      # discard partial line
            pos = f.tell()
            line = f.readline()
            if line and pos not in seen:
                seen.add(pos)
                lengths.append(len(line))
                lines.append(line.decode("utf-8").rstrip("\r\n"))
    df = pd.read_csv(io.StringIO(header_line + "\n" + "\n".join(lines)), low_memory=False)
    return df, float(np.mean(lengths))


# --------------------------------------------------------------------------- stats
class SampleStats:
    """Accumulates audit statistics chunk by chunk (no concatenation of chunks)."""

    def __init__(self, roles: dict):
        self.roles = roles
        self.rows = 0
        self.missing = None
        self.dtypes: dict[str, set] = {}
        self.label_counts = Counter()
        self.exp_ids, self.run_ids = set(), set()
        self.exp_run_pairs = Counter()
        self.row_hashes = Counter()
        self.col_hash_parts: dict[str, list] = {}
        self.non_numeric = Counter()
        self.nonfinite = Counter()
        self.signal_ranges = {}
        self.signal_moments = {}
        self.constant_rows = Counter()
        self.negative = Counter()

    def update(self, df: pd.DataFrame) -> None:
        r = self.roles
        self.rows += len(df)
        miss = df.isna().sum()
        self.missing = miss if self.missing is None else self.missing.add(miss, fill_value=0)
        for c, dt in df.dtypes.items():
            self.dtypes.setdefault(c, set()).add(str(dt))

        num = df.apply(pd.to_numeric, errors="coerce")
        self.non_numeric.update({c: int(v) for c, v in (num.isna() & df.notna()).sum().items() if v})

        for c in r["label"]:
            self.label_counts.update(df[c].astype("string").fillna("<NA>").tolist())
        if r["exp_id"]:
            self.exp_ids.update(df[r["exp_id"][0]].dropna().tolist())
        if r["run_id"]:
            self.run_ids.update(df[r["run_id"][0]].dropna().tolist())
        if r["exp_id"] and r["run_id"]:
            self.exp_run_pairs.update(zip(df[r["exp_id"][0]], df[r["run_id"][0]]))

        self.row_hashes.update(pd.util.hash_pandas_object(df, index=False).tolist())
        for c in df.columns:
            self.col_hash_parts.setdefault(c, []).append(int(pd.util.hash_pandas_object(df[c], index=False).sum()))

        for name in ("current", "voltage"):
            cols = r[name]
            if not cols:
                continue
            a = num[cols].to_numpy(dtype=float)
            fin = np.isfinite(a)
            self.nonfinite[name] += int((~fin & ~np.isnan(a)).sum())
            af = np.where(fin, a, np.nan)
            lo, hi = np.nanmin(af), np.nanmax(af)
            plo, phi = self.signal_ranges.get(name, (np.inf, -np.inf))
            self.signal_ranges[name] = (min(plo, lo), max(phi, hi))
            s, ss, n = self.signal_moments.get(name, (0.0, 0.0, 0))
            self.signal_moments[name] = (s + np.nansum(af), ss + np.nansum(af**2), n + int(fin.sum()))
            self.negative[name] += int((af < 0).sum())
            self.constant_rows[name] += int((np.nanmax(af, axis=1) == np.nanmin(af, axis=1)).sum())

    # ---- derived
    def duplicate_rows(self) -> int:
        return sum(n - 1 for n in self.row_hashes.values() if n > 1)

    def identical_columns(self) -> list[list[str]]:
        groups: dict[tuple, list[str]] = {}
        for c, parts in self.col_hash_parts.items():
            groups.setdefault(tuple(parts), []).append(c)
        return [g for g in groups.values() if len(g) > 1]


def format_stats(title: str, st: SampleStats, roles: dict) -> list[str]:
    L = [f"\n{'=' * 78}\n{title}\n{'=' * 78}", f"Rows examined: {st.rows:,}"]

    total_missing = int(st.missing.sum())
    L.append(f"Missing values (total cells): {total_missing:,}")
    if total_missing:
        top = st.missing[st.missing > 0].sort_values(ascending=False)
        L.append(f"  Columns with missing values: {len(top)}")
        for c, v in top.head(25).items():
            L.append(f"    {c}: {int(v):,}")
    if st.non_numeric:
        L.append(f"Non-numeric cells by column (first 25): {dict(list(st.non_numeric.items())[:25])}")
    else:
        L.append("Non-numeric cells: none")

    L.append("\nLabel distribution:")
    tot = sum(st.label_counts.values())
    for k, v in sorted(st.label_counts.items(), key=lambda kv: kv[0]):
        L.append(f"  {k:>6}: {v:>8,}  ({v / tot:6.2%})")
    present = set()
    for k in st.label_counts:
        try:
            f = float(k)
            if f.is_integer():
                present.add(int(f))
        except ValueError:
            pass
    L.append(f"  -1 present: {-1 in present} | 0 present: {0 in present} | 1 present: {1 in present}")
    unexpected = [k for k in st.label_counts if k == "<NA>" or not _is_int_in(k, EXPECTED_LABELS)]
    L.append(f"  Unexpected label values: {unexpected or 'none'}")

    L.append(f"\nDistinct experiment IDs: {len(st.exp_ids)}  -> {_preview(sorted(st.exp_ids))}")
    L.append(f"Distinct welding run IDs: {len(st.run_ids)}  -> {_preview(sorted(st.run_ids))}")
    if st.exp_run_pairs:
        L.append(f"Distinct (exp_id, welding_run_id) pairs: {len(st.exp_run_pairs)}")
        rows_per = np.array(list(st.exp_run_pairs.values()))
        L.append(f"  Rows per (exp, run): min={rows_per.min()}, median={np.median(rows_per):.0f}, "
                 f"max={rows_per.max()}")
        run_to_exps: dict = {}
        for (e, rr) in st.exp_run_pairs:
            run_to_exps.setdefault(rr, set()).add(e)
        shared = sum(1 for s in run_to_exps.values() if len(s) > 1)
        L.append(f"  welding_run_id values appearing in >1 experiment: {shared} "
                 f"({'run IDs are NOT globally unique; use (exp_id, run_id) as the key' if shared else 'run IDs unique across experiments in this sample'})")
        if roles["label"]:
            pass

    L.append("\nSignal value checks:")
    for name in ("current", "voltage"):
        if name not in st.signal_ranges:
            continue
        lo, hi = st.signal_ranges[name]
        s, ss, n = st.signal_moments[name]
        mean = s / n
        std = np.sqrt(max(ss / n - mean**2, 0))
        L.append(f"  {name:8s}: min={lo:.4f}  max={hi:.4f}  mean={mean:.3f}  std={std:.3f}  "
                 f"negative cells={st.negative[name]:,}  inf cells={st.nonfinite[name]:,}  "
                 f"flat (constant) rows={st.constant_rows[name]:,}")

    L.append(f"\nDuplicate rows (exact, within this sample): {st.duplicate_rows():,}")
    ident = st.identical_columns()
    if ident:
        L.append(f"Columns with identical values in this sample: {len(ident)} group(s)")
        for g in ident[:20]:
            L.append(f"  {g}")
    else:
        L.append("Columns with identical values in this sample: none")
    return L


def _is_int_in(k: str, allowed: set) -> bool:
    try:
        f = float(k)
        return f.is_integer() and int(f) in allowed
    except ValueError:
        return False


def _preview(vals, n=15) -> str:
    vals = list(vals)
    return str(vals[:n]) + (f" ... (+{len(vals) - n} more)" if len(vals) > n else "")


def label_by_group(df: pd.DataFrame, roles: dict) -> list[str]:
    """Is the label constant within each (exp, run)? Matters for how rows can be grouped."""
    if not (roles["label"] and roles["exp_id"] and roles["run_id"]):
        return []
    lab, e, r = roles["label"][0], roles["exp_id"][0], roles["run_id"][0]
    nun = df.groupby([e, r])[lab].nunique()
    per_exp = df.groupby(e)[lab].agg(lambda s: dict(Counter(s.tolist())))
    L = [f"\n(exp, run) groups with more than one label value: {int((nun > 1).sum())} of {len(nun)}",
         "Label counts per experiment (positional sample):"]
    for k, v in per_exp.items():
        L.append(f"  exp {k}: {dict(sorted(v.items()))}")

    # Per-label signal summary (descriptive only; helps interpret label semantics, e.g. -1)
    cur = df[roles["current"]].to_numpy(float)
    vol = df[roles["voltage"]].to_numpy(float)
    L.append("\nPer-label signal summary (positional sample; row-level means, then median across rows):")
    L.append(f"  {'label':>5} {'rows':>6} {'I mean':>9} {'I std':>8} {'I min':>8} {'V mean':>8} "
             f"{'V std':>7} {'V max':>7} {'rows I<10A mean':>16}")
    for lv in sorted(df[lab].unique()):
        m = (df[lab] == lv).to_numpy()
        c, v = cur[m], vol[m]
        L.append(f"  {lv:>5} {m.sum():>6} {np.median(c.mean(1)):9.2f} {np.median(c.std(1)):8.2f} "
                 f"{np.median(c.min(1)):8.2f} {np.median(v.mean(1)):8.2f} {np.median(v.std(1)):7.2f} "
                 f"{np.median(v.max(1)):7.2f} {int((c.mean(1) < 10).sum()):>16}")

    # Do consecutive rows of the same run look like contiguous windows of one signal?
    first, last = roles["current"][0], roles["current"][-1]
    head_rows = pd.read_csv(CSV_PATH, nrows=200, usecols=[lab, e, r, first, last])
    same = (head_rows[r].values[1:] == head_rows[r].values[:-1])
    jump = np.abs(head_rows[first].values[1:] - head_rows[last].values[:-1])[same]
    within = np.abs(np.diff(df[roles["current"]].to_numpy(float), axis=1))
    L.append(f"\nContinuity check (first 200 rows, consecutive rows of the same run): "
             f"median |I_000(next) - I_199(prev)| = {np.median(jump):.2f} A vs. median within-row step "
             f"{np.median(within):.2f} A")
    return L


# --------------------------------------------------------------------------- main
def run_audit() -> str:
    t0 = time.time()
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {CSV_PATH}")
    size = CSV_PATH.stat().st_size

    header = read_header(CSV_PATH)
    header_line = ",".join(header)
    roles = classify_columns(header)
    name_dupes = [c for c, n in Counter(header).items() if n > 1]
    stripped_dupes = [c for c, n in Counter(h.strip().lower() for h in header).items() if n > 1]

    R = ["WeldSense-ML — REAL DATASET AUDIT (read-only, sample-based)",
         f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
         f"File: {CSV_PATH}",
         f"File size: {size:,} bytes ({size / 1024**3:.2f} GiB, {size / 1e9:.2f} GB)",
         "Original CSV was opened read-only and not modified. Full file was NOT loaded into memory.",
         "No models were trained."]

    R.append(f"\n{'=' * 78}\nSCHEMA (from actual header)\n{'=' * 78}")
    R.append(f"Total columns: {len(header)}")
    R.append(f"First 5 columns: {header[:5]}")
    R.append(f"Last 3 columns: {header[-3:]}")
    for role in ("label", "exp_id", "run_id"):
        R.append(f"{role:9s} column(s): {roles[role] or 'NOT FOUND'}")
    for role in ("current", "voltage"):
        cols = roles[role]
        if cols:
            miss, dup = index_gaps(cols)
            R.append(f"{role:9s} columns: {len(cols)}  ({cols[0]} .. {cols[-1]})  "
                     f"index gaps: {miss or 'none'}  duplicated indices: {dup or 'none'}")
        else:
            R.append(f"{role:9s} columns: NOT FOUND")
    R.append(f"Other / unrecognised columns: {roles['other'] or 'none'}")
    R.append(f"Duplicate column names (exact): {name_dupes or 'none'}")
    R.append(f"Duplicate column names (case/whitespace-insensitive): {stripped_dupes or 'none'}")
    if roles["current"] and roles["voltage"] and len(roles["current"]) != len(roles["voltage"]):
        R.append("WARNING: current and voltage have different numbers of samples per row.")

    # ---- A: head sample (chunked)
    head = SampleStats(roles)
    first_chunk = None
    with open(CSV_PATH, "r", encoding="utf-8") as fh:   # read-only handle
        for chunk in pd.read_csv(fh, chunksize=CHUNK_SIZE, nrows=HEAD_ROWS, low_memory=False):
            if first_chunk is None:
                first_chunk = chunk.head(1000)
            head.update(chunk)

    R.append(f"\n{'=' * 78}\nDATA TYPES (pandas inference on first {CHUNK_SIZE:,}-row chunk)\n{'=' * 78}")
    for c in roles["label"] + roles["exp_id"] + roles["run_id"] + roles["other"]:
        R.append(f"  {c}: {sorted(head.dtypes[c])}")
    for role in ("current", "voltage"):
        dts = Counter(t for c in roles[role] for t in head.dtypes[c])
        R.append(f"  {role} columns dtypes: {dict(dts)}")

    R += format_stats(f"SAMPLE A — first {HEAD_ROWS:,} rows (chunked, chunksize={CHUNK_SIZE:,})", head, roles)

    # ---- B: positional sample
    pos_df, avg_line = positional_sample(CSV_PATH, header_line, POS_SAMPLES)
    pos = SampleStats(roles)
    pos.update(pos_df)
    R += format_stats(f"SAMPLE B — {len(pos_df):,} rows at evenly spaced byte offsets across the whole file",
                      pos, roles)
    R += label_by_group(pos_df, roles)

    # ---- row-count estimate
    R.append(f"\nEstimated total rows (file size / avg sampled line length, approx.): "
             f"~{int(size / avg_line):,}  (not an exact count; the full file was not scanned)")

    R.append(f"\nAudit runtime: {time.time() - t0:.1f} s")
    text = "\n".join(R) + "\n"
    return text


def main() -> None:
    text = run_audit()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
