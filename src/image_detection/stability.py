"""Training stability monitor (added after a preliminary one-epoch FP16 run produced saturated scores; the cause
was not identified, because that run also differed in warm-up, length and learning-rate schedule).

Attach to an Ultralytics trainer. Uses VALIDATION images only (never the test split).

  * Execution-dtype probe: forward hooks record the dtype actually produced by the first convolution and by
    the final classification convolution during the first training batches, plus the active autocast dtype.
  * After every epoch (on_fit_epoch_end): copies the EMA model, runs it in FP32 eval mode on a fixed set of
    validation images and records raw (pre-NMS) class-score saturation, raw logit range and the eval-mode vs
    batch-statistics activation ratio at the head. Also records train/val losses, mAP, epoch time, GPU memory
    and the batch size actually in use.
  * Stop rule (predeclared): stop after the epoch if any loss is non-finite, if more than SAT_STOP of anchors
    score > 0.5, if val class loss > LOSS_RATIO_STOP x train class loss, if any validation loss component
    exceeds SPIKE_FACTOR x its lowest value so far (validation-loss spike), or if the batch size changed.
  * forbid_batch_reduction=True: Ultralytics 8.4.218 halves the batch and retries after a CUDA out-of-memory
    error in the FIRST epoch (trainer._oom_retries < 3). The monitor sets that counter to its limit at the start
    of every epoch, so any OOM raises and stops training instead of silently changing the batch size.
Every record is appended to <run>/stability.jsonl.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

SAT_STOP = 0.05            # >5% of anchors with score > 0.5 = widespread saturation (smoke run: 50%; healthy: ~0.1%)
LOSS_RATIO_STOP = 10.0     # val cls loss > 10x train cls loss (smoke run: 1918.8 vs 3.8)
SPIKE_FACTOR = 2.0         # a validation loss component above 2x its lowest value so far = abnormal spike
N_IMAGES = 32


def load_images(val_dir: Path, n: int = N_IMAGES, imgsz: int = 800) -> torch.Tensor:
    import cv2
    from ultralytics.data.augment import LetterBox
    paths = sorted(Path(val_dir).glob("*.jpg"))[:n]
    ims = [LetterBox((imgsz, imgsz), auto=False)(image=cv2.imread(str(p)))[..., ::-1].copy() for p in paths]
    return torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def saturation_report(model: torch.nn.Module, x_uint8: torch.Tensor, device) -> dict:
    """FP32 eval-mode raw head statistics on a copy of `model` (the original is not touched)."""
    net = copy.deepcopy(model).float().to(device).eval()
    head = net.model[-1]
    x = x_uint8.to(device).float() / 255

    def run(batch_stats: bool):
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.train(batch_stats)
                if batch_stats:
                    m.momentum = 0.0
        feats, logits = [], []
        hs = [seq.register_forward_hook(lambda mod, i, o: logits.append(o.float())) for seq in head.cv3]
        hs += [head.cv3[k][-2].register_forward_hook(lambda mod, i, o: feats.append(float(o.float().abs().amax())))
               for k in range(len(head.cv3))]
        y = net(x)
        for h in hs:
            h.remove()
        y = y[0] if isinstance(y, (list, tuple)) else y
        s = y[:, 4:].float().max(1).values
        L = torch.cat([v.flatten() for v in logits])
        return s, L, max(feats)

    s, L, feat_eval = run(False)
    _, _, feat_bs = run(True)
    del net
    return {"anchors_score_gt_0.5": float((s > 0.5).float().mean()), "score_p99": float(s.quantile(0.99)),
            "score_max": float(s.max()), "logit_min": float(L.min()), "logit_max": float(L.max()),
            "head_feature_max_eval": feat_eval, "head_feature_max_batchstats": feat_bs,
            "eval_vs_batchstats_ratio": feat_eval / max(feat_bs, 1e-9)}


def stop_reasons(train_losses: dict, val_metrics: dict, saturation: float, batch_size: int,
                 expected_batch: int | None, best_val_loss: dict) -> list[str]:
    """Predeclared stop rules. Updates `best_val_loss` (lowest value so far per validation loss component)."""
    reasons = []
    vals = list(train_losses.values()) + [v for k, v in val_metrics.items() if "loss" in k]
    if not all(math.isfinite(v) for v in vals):
        reasons.append("non-finite loss")
    if saturation > SAT_STOP:
        reasons.append(f"saturation: {saturation:.1%} of anchors > 0.5")
    tc = next((v for k, v in train_losses.items() if "cls" in k), None)
    vc = next((v for k, v in val_metrics.items() if k.startswith("val/") and "cls" in k), None)
    if tc and vc and vc > LOSS_RATIO_STOP * tc:
        reasons.append(f"val cls loss {vc:.2f} > {LOSS_RATIO_STOP:g} x train cls loss {tc:.2f}")
    for k, v in val_metrics.items():
        if k.startswith("val/") and math.isfinite(v):
            low = best_val_loss.get(k)
            if low is not None and v > SPIKE_FACTOR * low:
                reasons.append(f"validation loss spike: {k} {v:.3f} > {SPIKE_FACTOR:g} x lowest so far {low:.3f}")
            best_val_loss[k] = v if low is None else min(low, v)
    if expected_batch and batch_size != expected_batch:
        reasons.append(f"batch size changed to {batch_size}")
    return reasons


def _scalar(v):
    return float(v.item() if hasattr(v, "item") else v)


class StabilityMonitor:
    def __init__(self, val_dir: Path, imgsz: int = 800, expected_batch: int | None = None,
                 forbid_batch_reduction: bool = True):
        self.x = load_images(val_dir, imgsz=imgsz)
        self.expected_batch = expected_batch
        self.forbid_batch_reduction = forbid_batch_reduction
        self.best_val_loss: dict[str, float] = {}
        self.dtype_probe: list[dict] = []
        self._hooks = []
        self._t0 = None
        self.records: list[dict] = []
        self.stop_reason = None

    # ---- callbacks
    def on_train_start(self, trainer):
        model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        first_conv = model.model[0].conv
        cls_conv = model.model[-1].cv3[0][-1]

        def probe(name):
            def hook(mod, inp, out):
                if mod.training and len([d for d in self.dtype_probe if d["layer"] == name]) < 3:
                    self.dtype_probe.append({
                        "layer": name, "input_dtype": str(inp[0].dtype), "output_dtype": str(out.dtype),
                        "weight_dtype": str(mod.weight.dtype), "autocast_enabled": torch.is_autocast_enabled("cuda"),
                        "autocast_dtype": str(torch.get_autocast_dtype("cuda"))})
            return hook
        self._hooks = [first_conv.register_forward_hook(probe("model.0.conv")),
                       cls_conv.register_forward_hook(probe("head.cls_final_conv"))]

    def on_train_epoch_start(self, trainer):
        if self.forbid_batch_reduction:
            if not hasattr(trainer, "_oom_retries"):
                raise RuntimeError("Ultralytics internals changed: cannot disable OOM batch reduction safely")
            trainer._oom_retries = 3          # Ultralytics raises instead of halving the batch once this is 3
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._t0 = time.time()

    def on_fit_epoch_end(self, trainer):
        if self._hooks and len(self.dtype_probe) >= 6:
            for h in self._hooks:
                h.remove()
            self._hooks = []
        t = trainer.tloss
        train_losses = {k: _scalar(v) for k, v in t.items()} if isinstance(t, dict) else \
            {n: _scalar(v) for n, v in zip(trainer.loss_names, t)}
        m = {k: _scalar(v) for k, v in trainer.metrics.items()}
        rec = {"epoch": trainer.epoch + 1, "epoch_seconds": round(time.time() - self._t0, 1),
               "batch_size": trainer.batch_size, "train_losses": train_losses, "val_metrics": m,
               "gpu_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
               "gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
               "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
               "lr": [round(g["lr"], 6) for g in trainer.optimizer.param_groups],
               "ema_fp32_eval": saturation_report(trainer.ema.ema, self.x, trainer.device)}
        if self.records == [] and self.dtype_probe:
            rec["execution_dtype_probe"] = self.dtype_probe
        reasons = stop_reasons(train_losses, m, rec["ema_fp32_eval"]["anchors_score_gt_0.5"], trainer.batch_size,
                               self.expected_batch, self.best_val_loss)
        rec["stop_reasons"] = reasons
        self.records.append(rec)
        with open(Path(trainer.save_dir) / "stability.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if reasons:
            self.stop_reason = reasons
            trainer.stop = True

    def attach(self, model):
        for ev in ("on_train_start", "on_train_epoch_start", "on_fit_epoch_end"):
            model.add_callback(ev, getattr(self, ev))
