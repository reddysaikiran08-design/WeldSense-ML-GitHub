"""Image-branch reliability at inference time (shared by the experiment and the dashboard).

detect_with_embedding(model, image)
    Runs the EXISTING detector call (src.image_detection.inference.detect, unchanged: imgsz 800,
    confidence floor 0.01, Ultralytics NMS) while a forward hook records the output of the backbone's
    last block (YOLO11s layer 10, C2PSA, 512 channels). Global average pooling over the spatial grid
    gives a 512-d image embedding used only for novelty scoring. Detections are identical to detect().

ImageReliability (loaded from results/reliability/image/image_reliability_model.joblib)
    calibrator  maps a detection's raw confidence (and class) to q = calibrated probability that the
                detection is correct (same class, IoU >= 0.5 with an annotated defect). Fitted on the
                VALIDATION split only.
    novelty     Mahalanobis distance of the embedding to the TRAINING-split embeddings; threshold =
                0.99 quantile on the validation split.
    policy      thresholds fitted on the validation split (see src.reliability.policy).

Candidate detections are those with raw confidence >= CAND_CONF (0.05, the lowest value the dashboard
slider can show). The image-level uncertainty is the ambiguity mass A = sum_i 4 q_i (1 - q_i) over the
candidates, computed from the calibrated q or from the raw confidence, whichever ranked image errors
better on the validation split (recorded in the artifact as uncertainty_source). A detection whose
calibrated q has 4 q (1 - q) >= BORDERLINE (q between 0.25 and 0.75) is marked "borderline".
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from src.image_detection import inference as inf
from src.reliability import policy as rp
from src.reliability.calibration import Calibrator
from src.reliability.novelty import MahalanobisNovelty

ARTIFACT = inf.RESULTS_DIR.parent / "reliability" / "image" / "image_reliability_model.joblib"
EMBED_LAYER = 10
CAND_CONF = 0.05
BORDERLINE = 0.75
ARTIFACT_VERSION = 1


class ReliabilityUnavailable(RuntimeError):
    """The image reliability artifact is missing or inconsistent."""


def _embed_layer(model):
    """The layer the predictor actually runs. Ultralytics builds its predictor (with a fused copy of the
    network) on the first predict call, so the hook must go on the predictor's network, not model.model."""
    if getattr(model, "predictor", None) is None or getattr(model.predictor, "model", None) is None:
        inf.detect(model, Image.new("RGB", (64, 32)))           # warm-up builds the predictor
    net = model.predictor.model
    net = getattr(net, "model", net)                             # AutoBackend -> DetectionModel
    return net.model[EMBED_LAYER]


def detect_with_embedding(model, image) -> tuple[pd.DataFrame, np.ndarray]:
    layer = _embed_layer(model)
    cap: dict = {}
    h = layer.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", o.detach()))
    try:
        dets = inf.detect(model, image)
    finally:
        h.remove()
    if "x" not in cap:
        raise RuntimeError("embedding hook did not fire")
    emb = cap["x"].float().mean(dim=(2, 3))[0].cpu().numpy().astype(np.float64)
    return dets, emb


def ambiguity(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return 4.0 * q * (1.0 - q)


class ImageReliability:
    def __init__(self, art: dict):
        need = {"calibrator", "novelty", "policy", "cand_conf", "embed_layer", "artifact_version", "uncertainty_source"}
        if not need <= set(art):
            raise ReliabilityUnavailable("image reliability artifact is incomplete")
        if art["artifact_version"] != ARTIFACT_VERSION or art["embed_layer"] != EMBED_LAYER or art["cand_conf"] != CAND_CONF:
            raise ReliabilityUnavailable("image reliability artifact does not match this code version")
        self.art = art
        self.calibrator = Calibrator.from_dict(art["calibrator"])
        self.novelty = MahalanobisNovelty.from_dict(art["novelty"])
        self.policy = rp.Policy.from_dict(art["policy"])
        if art["uncertainty_source"] not in ("calibrated", "raw"):
            raise ReliabilityUnavailable("unknown uncertainty source in the reliability artifact")
        self.uncertainty_source = art["uncertainty_source"]

    @classmethod
    def load(cls, path: Path = ARTIFACT) -> "ImageReliability":
        path = Path(path)
        if not path.exists():
            raise ReliabilityUnavailable(f"Reliability model not found ({path.name}). Create it with: "
                                         "python -m src.reliability.image_experiment")
        try:
            art = joblib.load(path)
        except Exception as exc:                                  # pragma: no cover - corrupt file
            raise ReliabilityUnavailable(f"Could not load {path.name}: {exc}") from exc
        return cls(art)

    def calibrate(self, dets: pd.DataFrame) -> pd.DataFrame:
        """Candidate detections with calibrated confidence q and the borderline flag."""
        c = dets[dets.confidence >= CAND_CONF].reset_index(drop=True).copy()
        q = self.calibrator.predict(c.confidence.to_numpy(), c.class_id.to_numpy()) if len(c) else np.zeros(0)
        c["calibrated_confidence"] = q
        c["borderline"] = ambiguity(q) >= BORDERLINE
        return c

    def assess(self, dets: pd.DataFrame, embedding: np.ndarray) -> dict:
        cand = self.calibrate(dets)
        basis = cand.calibrated_confidence if self.uncertainty_source == "calibrated" else cand.confidence
        A = float(ambiguity(basis.to_numpy()).sum())
        d = float(self.novelty.score(embedding.reshape(1, -1))[0])
        dec = rp.decide(A, d, self.policy)
        return {**dec, "ambiguity_mass": A, "novelty_distance": d, "n_candidates": int(len(cand)),
                "n_borderline": int(cand.borderline.sum()), "candidates": cand}
