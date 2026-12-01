"""Train YOLO11s on the acquisition-grouped LoHi-WELD split (train split only; validation for model selection).

The test split is never passed to training. Model selection = Ultralytics' best.pt, i.e. the epoch with
the highest validation fitness (0.1 * mAP@0.5 + 0.9 * mAP@0.5:0.95), declared before training.

Usage:
    python -m src.image_detection.train --name smoke --epochs 1
    python -m src.image_detection.train --name yolo11s_full
Outputs: results/image_detection/runs/<name>/ (weights/best.pt, last.pt, results.csv, plots, args.yaml)
         + run_config.json with environment and data fingerprints. Existing run folders are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

from src.image_detection.config import PROCESSED_ROOT, PROJECT_ROOT, RESULTS_DIR, SEED

RUNS_DIR = RESULTS_DIR / "runs"
PRETRAINED_DIR = PROJECT_ROOT / "data" / "image" / "pretrained"
DEFAULTS = dict(model="yolo11s.pt", imgsz=800, batch=16, epochs=150, patience=30, seed=SEED)


def disable_telemetry() -> None:
    """Ultralytics can send anonymous usage analytics; switch that off for this project."""
    from ultralytics import settings
    if settings.get("sync", False):
        settings.update({"sync": False})


def pretrained_path(name: str) -> Path:
    p = PRETRAINED_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Download the official weights first (see README).")
    return p


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def environment() -> dict:
    import torch
    import ultralytics
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"python": platform.python_version(), "os": platform.platform(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "ultralytics": ultralytics.__version__, "gpu": gpu,
            "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2) if gpu else None}


AMP_MODES = {"fp16": True, "bf16": "bf16", "off": False}


def train(name: str, epochs: int = DEFAULTS["epochs"], imgsz: int = DEFAULTS["imgsz"], batch: int = DEFAULTS["batch"],
          patience: int = DEFAULTS["patience"], model_name: str = DEFAULTS["model"], seed: int = DEFAULTS["seed"],
          workers: int = 4, amp: str = "fp16", monitor: bool = False) -> Path:
    disable_telemetry()
    from ultralytics import YOLO
    out = RUNS_DIR / name
    if out.exists():
        raise FileExistsError(f"{out} exists; choose another --name (runs are never overwritten)")
    data_yaml = PROCESSED_ROOT / "dataset.yaml"
    weights = pretrained_path(model_name)
    cfg = {"run": name, "data": str(data_yaml), "pretrained_weights": str(weights),
           "pretrained_sha256": file_sha256(weights),
           "dataset_manifest_sha256": file_sha256(PROCESSED_ROOT / "manifest.csv"),
           "precision_mode": amp,
           "train_args": dict(epochs=epochs, imgsz=imgsz, batch=batch, patience=patience, seed=seed,
                              deterministic=True, optimizer="auto", flipud=0.0, workers=workers, cache=False,
                              amp=AMP_MODES[amp]),
           "model_selection": "best.pt = epoch with the highest VALIDATION fitness "
                              "(0.1*mAP@0.5 + 0.9*mAP@0.5:0.95); test split not used during training",
           "environment": environment(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    model = YOLO(str(weights))
    mon = None
    if monitor:
        from src.image_detection.stability import StabilityMonitor
        mon = StabilityMonitor(PROCESSED_ROOT / "images" / "val", imgsz=imgsz, expected_batch=batch)
        mon.attach(model)
    t0 = time.time()
    model.train(data=str(data_yaml), project=str(RUNS_DIR), name=name, exist_ok=False, plots=True, val=True,
                verbose=True, **cfg["train_args"])
    cfg["training_seconds"] = round(time.time() - t0, 1)
    if mon is not None:
        cfg["stability_stop_reason"] = mon.stop_reason
        cfg["epochs_completed"] = len(mon.records)
    cfg["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    import torch
    if torch.cuda.is_available():
        cfg["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train YOLO11s on the acquisition-grouped LoHi-WELD split.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    ap.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    ap.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", choices=sorted(AMP_MODES), default="fp16",
                    help="mixed precision: fp16 (Ultralytics default), bf16, or off (FP32)")
    ap.add_argument("--monitor", action="store_true", help="per-epoch stability checks with automatic stop")
    a = ap.parse_args()
    print(train(a.name, a.epochs, a.imgsz, a.batch, a.patience, workers=a.workers, amp=a.amp, monitor=a.monitor))


if __name__ == "__main__":
    main()
