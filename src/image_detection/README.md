# Image branch — weld-bead defect detection (LoHi-WELD, YOLO11s)

An independent branch of WeldSense-ML that detects and localises four weld-bead defect types in images.
- **It does not touch the current/voltage signal pipeline.** It uses separate code, data, results and
  dependencies.
- **Its images are not the welds in the signal dataset**, and the two are never merged.

## 1. Dataset

- **LoHi-WELD** (Block, da Silva, Lazzaretti, Minetto; *IEEE Access* 2024,
  doi:10.1109/ACCESS.2024.3407019), from https://github.com/SylvioBlock/LoHi-Weld.
- **Licence:** the README says use is free, including commercially, with citation; there is no LICENSE file.
- **Contents:** 3,022 JPEG images (1,022 high-resolution about 779×192 px; 2,000 low-resolution about 174×40 px),
  22,412 boxes.
- **Provenance:** see `data/README.md`. A SHA-256 manifest of every raw file is in
  `raw_manifest_sha256.csv`, and the raw data is verified before and after every preparation run.
- **Audit:** `scripts/audit_image_dataset.py`; selected outputs in `results/image_dataset_audit/`.

## 2. Annotation format

- **Formats:** LabelMe JSON rectangles, plus the same boxes in YOLO format.
- **Classes:** 0 pore, 1 deposit, 2 discontinuity, 3 stain, matching the dataset's own `create_kfold.py`.
- **Labels used:** the dataset's YOLO files, checked against the **actual** image size and the JSON boxes.
  - Every low-resolution `_1` crop has a JSON header with width and height swapped, so JSON headers are never
    used for geometry.
  - Boxes are clipped to the image.
  - One degenerate box (a 1-px `deposit` on the edge) is excluded and recorded.
  - Boxes thinner than 2 px are kept and listed.
  - Result: 22,411 boxes.
- **No labels were added, changed or inferred.** The `OK`/`NG` file-name flag is **not** used as ground truth.

## 3. Split strategy (acquisition-grouped)

- **The official split is not used.** It splits individual images at random, so 80.5% of its low-resolution
  test images have their sibling crop in training.
- **Groups:**
  - Low resolution: the acquisition id (`YYMMDD_HHMMSS_counter_CAMn`). Both crops always go to the same split.
  - High resolution: no acquisition id is recoverable (identical archive timestamps, no EXIF, neighbouring ids
    no more similar than random pairs), so each image is its own group. The name prefix is used for
    stratification, and results are reported per prefix. **This is a known limitation.**
- **Method:** `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`; folds 0–2 go to test, 3–5 to
  validation and the rest to training.
- **Result:** train 2,114 / val 453 / test 455 images, with similar class shares in every split.
- **Outputs:** `results/image_detection/data_preparation/` (written by `prepare.py`).
- **Not measured:** how much the sibling crops in the official split would have changed the result.

## 4. Model

- **YOLO11s** (Ultralytics 8.4.218), 9.4 M parameters.
- **Transfer learning** from COCO-pretrained weights (`data/image/pretrained/yolo11s.pt`, SHA-256 recorded).
- **Why this size:** a small model suits 2,114 training images and a GPU with 8 GB of memory.

## 5. Training configuration

| Setting | Value |
|---|---|
| Image size | 800 (high-resolution images keep native width) |
| Batch | 16 |
| Epochs | max 150, early stopping patience 30 |
| Seed | 42, deterministic |
| Optimizer | auto → AdamW lr 0.00125, warm-up 3 epochs |
| Augmentation | Ultralytics defaults (mosaic, flips, HSV), no vertical flip |
| Precision | **BF16** |
| Model selection | best **validation** fitness (0.1·mAP@0.5 + 0.9·mAP@0.5:0.95) |

**Why BF16.** The FP16 mixed-precision default produced saturated predictions in a preliminary
one-epoch run, so BF16 was used. The preliminary and later runs also differed in warm-up, length and
learning-rate schedule, so the cause of that failure was not identified.

**Stability monitor** (`stability.py`). Runs after every epoch and stops training on any of:
- confidence saturation;
- non-finite losses;
- validation-loss spikes;
- a change in batch size (it also disables Ultralytics' automatic batch reduction after an out-of-memory error).

**Run** (`results/image_detection/runs/yolo11s_bf16_full/`):
- the best epoch was 31; early stopping ended training at epoch 61;
- 52 minutes of training; peak GPU memory 6.29 GB;
- no monitor stop was triggered.

Selected outputs: `results/image_detection/training_review/yolo11s_bf16_full/`. Checkpoints are not included
(see `models/README.md`).

## 6. Evaluation methodology

- **AP was computed once on the test split,** after model selection, with the pipeline first dry-run on
  validation (`evaluate.py`). The reliability analysis later used the test split a second time; nothing is
  fitted on it.
- **Standard metrics** use Ultralytics settings (conf ≥ 0.001, NMS IoU 0.7).
- **A fixed operating point, confidence 0.25** (Ultralytics' default, not tuned), is used for the confusion
  matrix and the example images.
- **Breakdowns:** high vs low resolution and per high-resolution prefix.
- **Outputs:** `results/image_detection/final_test_evaluation/`.

## 7. Results (held-out test split, 455 images)

| Class | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|
| **all** | 0.638 | 0.597 | **0.644** | **0.265** |
| pore | 0.634 | 0.437 | 0.559 | 0.196 |
| deposit | 0.588 | 0.579 | 0.589 | 0.252 |
| discontinuity | 0.692 | 0.762 | 0.790 | 0.335 |
| stain | 0.637 | 0.611 | 0.637 | 0.277 |

- **Validation vs test.** Validation gives mAP@0.5 0.644 and mAP@0.5:0.95 0.264, so the two
  splits agree. This indicates stability within LoHi-WELD and nothing beyond it.
- **At confidence 0.25, single-image inference** (same-class greedy matching, IoU ≥ 0.5; the path used by the
  dashboard and the reliability analysis): recall pore 0.430, deposit 0.561, discontinuity 0.740, stain 0.587;
  2,103 true positives, 875 false positives and 1,389 misses. 386 of 677 pores are missed.
- **The counts depend on the path.** Batched inference pads images to a square and changes the matches of 154 of
  455 images (2,072 / 830 / 1,420; 399 pores missed). The validator's confusion matrix leaves 374 pores without
  any counterpart and gives recall 0.417, 0.530, 0.752 and 0.579 for the four classes.
- **Main errors.** Missed pores, deposit ↔ stain confusion and loose localisation.

**Reliability layer.** Calibrated detection confidence, an image-level review policy and novelty
detection were added later without changing the detector. See
[`results/reliability/README.md`](../../results/reliability/README.md); the per-class Platt calibration
reduces the test detection ECE from 0.133 to 0.018. It does not cover localisation or missed defects.

## 8. Limitations

- **Small objects.** Localisation is modest (mAP@0.5:0.95 0.265), and small or clustered pores are often missed.
- **High-resolution grouping.** It cannot be reconstructed, so near-duplicate acquisitions across splits cannot
  be fully excluded for those images.
- **Scope of generalisation.** It is shown within LoHi-WELD only, not for other cameras, welding cells or
  materials.
- **Single run, single seed.** Variance across runs is unknown.
- **Detections are not an inspection decision,** and the model is not validated for industrial use.
- **Licence.** Ultralytics and its YOLO weights are AGPL-3.0.

## 9. How to run

Install the image dependencies as described in the main README. Training and evaluation need the prepared
dataset (`data/README.md`) and the weights (`models/README.md`).

Rebuild or verify the derived dataset:

```powershell
python -m src.image_detection.prepare --overwrite
```

Training (BF16, with the stability monitor; never overwrites an existing run):

```powershell
python -m src.image_detection.train --name <new_run> --amp bf16 --monitor
```

Review a run (validation only):

```powershell
python -m src.image_detection.review --run <run>
```

One-time test evaluation (refuses to overwrite):

```powershell
python -m src.image_detection.evaluate
```

**Inference in Python:**

```python
from src.image_detection import inference as inf
model = inf.load_detector()                          # results/image_detection/runs/yolo11s_bf16_full/weights/best.pt
image = inf.read_image(open("weld.jpg", "rb").read())
dets = inf.filter_conf(inf.detect(model, image), 0.25)   # class_name, confidence, x1, y1, x2, y2 (pixels)
inf.draw(image, dets).save("weld_detections.png")
```

**Dashboard:** run `python -m streamlit run app.py` and open the **Image Defect Detection**
tab. You can:
- upload a weld image (processed in memory, not saved), or pick an image from the test split;
- adjust the confidence threshold (default 0.25);
- see the boxes, per-class counts and confidence scores;
- for test images, optionally overlay the annotated ground truth.

The model runs once per image at confidence 0.01, and the slider filters the results. Tests show this gives the
same boxes as running the model at the slider's threshold.
