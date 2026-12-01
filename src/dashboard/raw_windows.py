"""Read-only random access to individual 2 ms windows of the real CSV.

The 2.49 GiB CSV is never loaded into memory. A one-off pass records the byte offset at which
every line starts (`build_row_index`); afterwards any row can be read with a single seek.

Safety:
  * the CSV is opened read-only ('rb'); nothing is ever written to data/raw/;
  * the index stores the CSV size and modification time and is rejected if either changed;
  * every row read is checked against the processed metadata (label, exp_id, welding_run_id)
    before it is returned, so a stale or wrong index can never show a mislabelled waveform.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src import config

INDEX_PATH = config.PROCESSED_DATA_DIR / "raw_row_offsets.npy"
INDEX_META_PATH = config.PROCESSED_DATA_DIR / "raw_row_offsets.json"
N_SAMPLES = config.REAL_SAMPLES_PER_SIGNAL          # 200 per channel
N_COLUMNS = 3 + 2 * N_SAMPLES                       # label, exp_id, welding_run_id, I_000.., V_000..
_BLOCK = 64 * 1024 * 1024


class RawDataError(RuntimeError):
    """Raised when a raw window cannot be read safely."""


@dataclass(frozen=True)
class RawWindow:
    row: int                     # 0-based data row (same as `source_row` / `row` in processed files)
    label: int
    exp_id: int
    welding_run_id: int
    current: np.ndarray          # 200 samples, A
    voltage: np.ndarray          # 200 samples, V


def _csv_signature(csv_path: Path) -> dict:
    st = csv_path.stat()
    return {"csv_path": str(csv_path), "csv_size": st.st_size, "csv_mtime_ns": st.st_mtime_ns}


def build_row_index(csv_path: Path = config.REAL_CSV_PATH, index_path: Path = INDEX_PATH,
                    meta_path: Path = INDEX_META_PATH) -> np.ndarray:
    """Scan the CSV once (read-only) and save the start offset of every data row."""
    if not csv_path.exists():
        raise RawDataError(f"Raw CSV not found: {csv_path}")
    starts = [np.array([0], dtype=np.int64)]
    pos = 0
    with open(csv_path, "rb") as fh:
        while True:
            buf = fh.read(_BLOCK)
            if not buf:
                break
            nl = np.flatnonzero(np.frombuffer(buf, dtype=np.uint8) == 10)
            starts.append(nl.astype(np.int64) + pos + 1)
            pos += len(buf)
    offsets = np.concatenate(starts)
    if offsets[-1] >= pos:                  # file ends with a newline -> no row starts there
        offsets = offsets[:-1]
    data_offsets = offsets[1:]              # drop the header line
    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(index_path, data_offsets)
    meta_path.write_text(json.dumps({**_csv_signature(csv_path), "n_rows": int(len(data_offsets)),
                                     "note": "byte offset of each data row; derived, read-only index"},
                                    indent=2), encoding="utf-8")
    return data_offsets


def load_row_index(csv_path: Path = config.REAL_CSV_PATH, index_path: Path = INDEX_PATH,
                   meta_path: Path = INDEX_META_PATH, build_if_missing: bool = True) -> np.ndarray:
    """Load the offset index; rebuild it if missing or if the CSV signature no longer matches."""
    if not csv_path.exists():
        raise RawDataError(f"Raw CSV not found: {csv_path}")
    if index_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sig = _csv_signature(csv_path)
        if meta.get("csv_size") == sig["csv_size"] and meta.get("csv_mtime_ns") == sig["csv_mtime_ns"]:
            return np.load(index_path)
    if not build_if_missing:
        raise RawDataError("Row index missing or out of date.")
    return build_row_index(csv_path, index_path, meta_path)


def read_window(row: int, offsets: np.ndarray, expected: dict | None = None,
                csv_path: Path = config.REAL_CSV_PATH) -> RawWindow:
    """Read one data row. `expected` = {'label','exp_id','welding_run_id'} from processed metadata."""
    if not 0 <= row < len(offsets):
        raise RawDataError(f"Row {row} out of range (0..{len(offsets) - 1}).")
    with open(csv_path, "rb") as fh:
        fh.seek(int(offsets[row]))
        line = fh.readline().decode("ascii").strip()
    parts = line.split(",")
    if len(parts) != N_COLUMNS:
        raise RawDataError(f"Row {row}: expected {N_COLUMNS} columns, found {len(parts)}.")
    values = np.asarray(parts[3:], dtype=np.float64)
    win = RawWindow(row=row, label=int(parts[0]), exp_id=int(parts[1]), welding_run_id=int(parts[2]),
                    current=values[:N_SAMPLES], voltage=values[N_SAMPLES:])
    if expected is not None:
        got = {"label": win.label, "exp_id": win.exp_id, "welding_run_id": win.welding_run_id}
        exp = {k: int(expected[k]) for k in got}
        if got != exp:
            raise RawDataError(f"Row {row}: raw metadata {got} does not match processed metadata {exp}.")
    return win


def read_windows(rows, offsets: np.ndarray, expected: list[dict] | None = None,
                 csv_path: Path = config.REAL_CSV_PATH) -> list[RawWindow]:
    return [read_window(r, offsets, None if expected is None else expected[i], csv_path)
            for i, r in enumerate(rows)]
