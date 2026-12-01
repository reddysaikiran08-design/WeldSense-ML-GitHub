# WeldSense-ML

**Group-Aware Evaluation of Weld Quality Prediction and Its Reliability in Two Independent Case Studies**

WeldSense-ML studies how far machine-learning predictions of weld quality, and the confidence attached to them,
hold up when the evaluation respects how welding data are grouped. It contains two independent case studies on
unrelated public datasets, a reliability analysis of each, and a Streamlit dashboard.

> **Research prototype.** Everything runs offline on recorded data. Nothing here is validated for industrial
> deployment, weld acceptance or safety decisions, and no new learning algorithm is proposed.

![The two independent case studies](docs/figures/framework.png)

## Contents

[Problem](#problem) · [Two independent branches](#two-independent-branches) · [Results](#results) ·
[Reliability analysis](#reliability-analysis) · [Dashboard](#dashboard) · [Installation](#installation) ·
[Data and models](#data-and-models) · [Testing](#testing) · [Reproduction](#reproduction) ·
[Limitations](#limitations) · [References](#references) · [Team](#team)

## Problem

A weld of a few seconds yields thousands of electrical cycles that share one set-up, and one image acquisition can
contribute several crops. Many samples therefore do not mean much independent evidence. If related samples are
spread over training and test data, the predictive error is underestimated. Holding groups out is necessary but
not sufficient: a model can rank whole groups correctly and still say little about variation inside them. The
same concern applies to confidence, which may no longer be valid for a new group.

> How robust are weld quality predictions, and the reliability estimates attached to them, under group-aware and
> within-group evaluation?

## Two independent branches

| | Electrical signals | Weld-bead images |
|---|---|---|
| Question | Is a single 2 ms welding cycle good or bad? | Where are the defects on the bead? |
| Data | *Metal Arc Welding* (Zenodo): 362,034 cycles, 4 experiments, 136 runs | LoHi-WELD: 3,022 images, 22,411 boxes after audit |
| Input | 200 current + 200 voltage samples at 100 kHz | grey-scale bead crops, two resolutions |
| Method | 14 or 46 features; logistic regression (LR), random forest (RF) | COCO-pretrained YOLO11s, fine-tuned |
| Classes | bad / good | pore, deposit, discontinuity, stain |
| Evaluation | leave one experiment out (LOEO); within-run AUROC | acquisition-grouped train / validation / test split |

**The branches are independent. There is no data pairing and no multimodal fusion**: the datasets show different
welds, and neither result supports the other.

```
current + voltage -> 2 ms cycles -> 14 / 46 features -> LR / RF -> LOEO, within-run AUROC -> reliability analysis
bead images -> annotation audit -> grouped split -> YOLO11s -> held-out test -> reliability analysis
```

## Results

Values are those of the final manuscript. Those recomputable from the distributed summaries are checked by
`tests/test_release_consistency.py`.

### Electrical signals (157,965 labelled cycles, LOEO)

| Model | Balanced accuracy (pooled) | Precision (bad) | Recall (bad) |
|---|---:|---:|---:|
| LR, 14 features | 0.701 | 0.794 | 0.620 |
| RF, 14 features | 0.587 | 0.700 | 0.412 |
| **LR, 46 features** | **0.715** | 0.818 | 0.614 |
| RF, 46 features | 0.619 | 0.742 | 0.449 |

- The run-level 95 % interval of the best model is 0.657–0.771. Results differ between held-out experiments
  (balanced accuracy 0.643, 0.687, 0.754 and 0.806).
- **Inside a run there is almost no separation.** Over the 58 runs that contain both classes, the mean within-run
  AUROC is 0.520 (0.489–0.553), against 0.5 for no separation. The score mostly reflects differences between runs.
- **Self-training brought no meaningful gain.** Adding confidently predicted unlabelled cycles changed balanced
  accuracy by +0.001, +0.005, +0.004 and −0.001 at 10, 25, 50 and 100 % of the labels (one seed). The reason was not
  tested.

![Signal data and results](docs/figures/signal_results.png)

### Weld-bead images (455 test images, 3,492 boxes)

| Class | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|
| pore | 0.634 | 0.437 | 0.559 | 0.196 |
| deposit | 0.588 | 0.579 | 0.589 | 0.252 |
| discontinuity | 0.692 | 0.762 | 0.790 | 0.335 |
| stain | 0.637 | 0.611 | 0.637 | 0.277 |
| **all** | **0.638** | **0.597** | **0.644** | **0.265** |

- Precision and recall are validator values at the confidence that maximises F1 on the test split (Ultralytics
  convention).
- Localisation is loose, and **most pores are missed**: 386 of 677 at confidence 0.25 (single-image inference). The
  count depends on the inference path and matching rule (see
  [`src/image_detection/README.md`](src/image_detection/README.md)).
- In the image-level split shipped with the dataset, 322 of 400 low-resolution test images have their pair partner in
  the training pool. Our split keeps pairs together; the effect of that pairing was not measured.

![Detections on two test images selected by rule](docs/figures/image_detections.png)

## Reliability analysis

Calibration, novelty scoring and a review policy are fitted without the evaluation data. The *Inspection Priority
Score* (IPS) combines uncertainty and novelty to order items for human attention. It is neither a severity nor a
safety score.

| | Outcome |
|---|---|
| Images, calibration | detection ECE 0.133 → 0.018 (score ≥ 0.05) and 0.234 → 0.026 (≥ 0.25), for the probability of a match at IoU 0.5 only |
| Images, policy | 66.4 % of images accepted; error 51.8 % → 46.2 % (5.7 points, interval 3.6 to 7.7): **a moderate benefit** |
| Images, ranking | IPS AURC 0.462 against an expected 0.518 for a random order; **not shown to outrank** novelty alone (0.484) or the largest single-box ambiguity (0.480) |
| Signals, calibration | pooled NLL improves (0.791 → 0.715) but ECE worsens (0.085 → 0.156) |
| Signals, policy | error of accepted cycles falls on experiments 2 (14.1 points) and 4 (4.2), is unclear on 1 (1.7) and **breaks down on experiment 3**: 34.2 % for accepted against 16.8 % for flagged cycles |

On experiment 3, inner validation had selected a nearly constant calibration map (slope 0.053), so that almost only
cycles predicted as bad were accepted. The pooled change (1.0 point, −2.4 to 4.2) hides this. The run-level interval
for experiment 3 (−24.3 to 2.0) includes zero, but balanced accuracy among accepted cycles falls to 0.509. The signal
protocol was revised after held-out results had been seen, so these results are exploratory. Details:
[`results/reliability/README.md`](results/reliability/README.md).

![Reliability on held-out data](docs/figures/reliability.png)

## Dashboard

Six tabs: Overview, Signal Explorer, Model Performance, Quality Prediction Demo, Image Defect Detection, and Trust &
Reliability. Research numbers are read from `results/`. No welding machine is connected.

| Works from a fresh clone | Needs additional files |
|---|---|
| Model Performance; Trust & Reliability; image test metrics | Overview, Signal Explorer and Quality Prediction Demo (signal data, processed features, demo model); live image detection (LoHi-WELD, trained weights) |

Missing files produce a notice. The screenshots below were taken with all data and models present.

![Image Defect Detection tab](docs/screenshots/image_detection.png)

<details><summary>More screenshots</summary>

![Overview tab](docs/screenshots/overview.png)
![Quality Prediction Demo tab](docs/screenshots/signal_prediction.png)

</details>

## Installation

The pinned versions need **Python 3.12 or newer**. Development and tests used Python 3.14.6 on Windows 11; other
versions and operating systems have not been tested, nor has installation into a new environment.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
python -m pip install -r requirements.txt
```

This is enough for the signal branch, the saved results and the dashboard.

**Image branch (optional).** Choose one:

```bash
# CPU or the default PyTorch build from PyPI (not tested)
python -m pip install -r requirements-image.txt

# NVIDIA GPU, CUDA 13.0 build used for training
python -m pip install -r requirements-image-cuda.txt
```

Start the dashboard from the project root:

```bash
python -m streamlit run app.py
```

## Data and models

No dataset and no trained model is included. See [`data/README.md`](data/README.md) for sources, terms, placement and
checksums, and [`models/README.md`](models/README.md) for the models.

## Testing

```bash
python -m unittest discover -s tests
```

Tests that need the datasets, trained models or the image dependencies are skipped when these are missing.

## Reproduction

Run from the project root after placing the data. Most steps refuse to replace existing outputs without
`--overwrite`; use a separate copy if you want to keep the distributed summaries. `src.evaluation`, `src.run_level`
and `src.advanced_evaluation` also accept `--output-dir`.

```bash
# Signal branch
python -m src.extract_real_features
python -m src.evaluation
python -m src.run_level
python -m src.extract_advanced_features
python -m src.advanced_evaluation
python -m src.multiwindow extract
python -m src.multiwindow evaluate
python -m src.semi_supervised
python -m src.final_model                     # demonstration model for the dashboard only

# Image branch
python scripts/audit_image_dataset.py
python -m src.image_detection.prepare
python -m src.image_detection.train --name yolo11s_bf16_full --amp bf16 --monitor
python -m src.image_detection.evaluate

# Reliability analysis
python -m src.reliability.signal_experiment
python -m src.reliability.image_experiment
python -m src.reliability.report
```

The intervals, the within-run AUROC values and the random-order expectation quoted above come from the manuscript's
analysis, which is not part of this repository. Retraining may give different detector weights.

A separate synthetic prototype (`python -m src.train --regenerate`) generates simulated welds for demonstration. Its
scores say nothing about real welding.

## Project structure

```
app.py                    Streamlit dashboard
src/                      signal pipeline
src/image_detection/      image pipeline
src/reliability/          calibration, novelty, review policy
src/dashboard/            dashboard helpers
scripts/                  LoHi-WELD dataset audit
tests/                    unit and consistency tests
results/                  selected result summaries and figures
docs/                     figures and screenshots
data/, models/            instructions only
```

## Limitations

- **Signals:** four experiments, two per joint type, and 445 labelled segments; labels stem from sparse destructive
  inspection and their spatial extent is undocumented. LOEO tests a new experiment within known joint types; no joint
  type was held out. No random-split control and one seed. The experiment-to-joint mapping comes from code published
  with related work. The 46-feature LR was carried forward after its held-out results were known.
- **Images:** one dataset, one production line, one training run. High-resolution images could not be grouped, the
  annotations come from a single source, and there was no external test.
- **Reliability:** the image test split was used twice, the signal protocol was revised after seeing results, many
  exploratory intervals are uncorrected, novelty was tested only by proxies, and detection calibration ignores
  localisation and missed defects.
- **Scope:** offline analyses of recorded data. Fusion would need signals and images of the same welds.

## References

Datasets (cite them if you use them):

- Y. Hahn, A. Königsfeld, H. Tercan, G. Buchholz, M. Purrio, M. Angerhausen, R. Meyes, T. Meisen, *Metal Arc Welding*,
  Zenodo, 2025. [doi:10.5281/zenodo.15497262](https://doi.org/10.5281/zenodo.15497262) (CC BY 4.0)
- S. B. Block, R. D. da Silva, A. E. Lazzaretti, R. Minetto, "LoHi-WELD: A Novel Industrial Dataset for Weld Defect
  Detection and Classification, a Deep Learning Study, and Future Perspectives," *IEEE Access*, vol. 12,
  pp. 77442–77453, 2024. [doi:10.1109/ACCESS.2024.3407019](https://doi.org/10.1109/ACCESS.2024.3407019). The weld
  images shown here come from this dataset.

Methods and related work:

- D. R. Roberts *et al.*, "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic
  structure," *Ecography*, 2017. doi:10.1111/ecog.02881
- Y. Hahn *et al.*, "Out of Distribution Detection for Efficient Continual Learning in Quality Prediction for Arc
  Welding," CIKM 2025. doi:10.1145/3746252.3761535
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On Calibration of Modern Neural Networks," ICML 2017.
- F. Küppers, J. Kronenberger, A. Shantia, A. Haselhoff, "Multivariate Confidence Calibration for Object Detection,"
  CVPR Workshops, 2020.
- Y. Geifman, G. Uziel, R. El-Yaniv, "Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers," ICLR 2019.
- K. Lee, K. Lee, H. Lee, J. Shin, "A Simple Unified Framework for Detecting Out-of-Distribution Samples and
  Adversarial Attacks," NeurIPS 2018.
- G. Jocher, J. Qiu, *Ultralytics YOLO11*, software, 2024. https://github.com/ultralytics/ultralytics

## Team

SaiKiran Reddy, P. Nithin Reddy and Prakash Marimuthu, Department of Mechanical Engineering, Amrita School of
Engineering, Amrita Vishwa Vidyapeetham, Bengaluru, India (authors of the accompanying manuscript).

## Licence

No licence has been chosen yet, so no permission to reuse this code is granted at present. The datasets and
third-party software keep their own terms; Ultralytics, used by the image branch, is AGPL-3.0.
