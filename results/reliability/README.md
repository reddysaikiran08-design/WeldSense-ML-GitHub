# Reliability analysis

Calibration, novelty scoring and a review policy for each branch, analysed separately. Predictions and detections are
never changed. Numbers are those of the final manuscript; intervals are 95 % bootstrap intervals over acquisition groups
(images) or runs (signals) and are exploratory.

## Method

- **Calibration.** Signals: probability of class bad. Images: probability that a candidate box (raw score ≥ 0.05) matches
  an annotation of its class with IoU ≥ 0.5; missed defects are outside its scope. Identity, temperature, Platt and
  isotonic maps (plus per-class Platt for images) compete on cross-validated negative log-likelihood (NLL).
- **Novelty.** Mahalanobis distance to one Gaussian with shrinkage covariance, fitted to standardised training features
  (46 features, or a 512-dimensional backbone embedding). Threshold: 0.99 quantile on held-out in-distribution data.
- **Selective prediction.** Items are accepted in ascending order of a score. Coverage is the accepted share; risk is
  the pooled error of accepted items (for images (FP + FN) / (TP + FP + FN)). AURC averages the risk over items.
- **Inspection Priority Score.** `IPS = 100 [w min(1, u/tau_u) + (1 - w) min(1, d/tau_d)]` with uncertainty u, novelty d.
  It orders items for attention and measures neither severity nor safety.
- **Fitting.** Images: validation split only. Signals: inner leave-one-experiment-out within the training experiments.

**Random-order baseline.** A random order has an expected AURC equal to the overall risk, up to a small ratio effect for
images (**0.518** on the image test split). The "random order" rows saved in `selective_metrics.csv` come from a single
shuffle (0.539 for that split) and should not be used as the baseline. The dashboard shows the expected value; the dashed
curve in its coverage plots is the single shuffle.

## Images (held-out test split)

| | raw | per-class Platt |
|---|---:|---:|
| Detection ECE, score ≥ 0.05 (6,780 boxes) | 0.133 | 0.018 |
| Detection ECE, score ≥ 0.25 (2,978 boxes) | 0.234 | 0.026 |
| Brier score, score ≥ 0.05 | 0.179 | 0.150 |

| Review score | AURC | Gain over random (interval) |
|---|---:|---|
| IPS | 0.462 | 0.031 to 0.083 |
| Largest single-box ambiguity | 0.480 | 0.012 to 0.072 |
| Novelty alone | 0.484 | 0.015 to 0.053 |
| Summed ambiguity | 0.504 | −0.020 to 0.052 |
| Random order (expected) | 0.518 | – |
| Detection count | 0.590 | −0.096 to −0.044 |

| Policy | Accepted | Error, all | Error, accepted |
|---|---:|---:|---:|
| All images (455) | 66.4 % | 51.8 % | 46.2 % |
| High resolution (155) | 57.4 % | 51.8 % | 48.4 % |
| Low resolution (300) | 71.0 % | 51.9 % | 44.7 % |

- The benefit is moderate: 5.7 points (3.6 to 7.7). Accepted images still have a 46.2 % error. They are less likely to
  need correction, not correct.
- IPS has the lowest AURC, but the intervals of its difference to novelty alone (−0.002 to 0.048) and to the largest
  single-box ambiguity (−0.007 to 0.041) include zero.
- The accepted images contain 50.1 % of the annotated defects but only 59 of 677 pores.
- Novelty flags 2.0 % of the unmodified test images (design about 1 %) and 62.9 to 100 % under artificial blur, noise or
  contrast loss. This is not evidence about real changes of camera, material or process.
- Counts use single-image inference. Batched inference pads images and changes the matches of 154 of 455 images.

## Signals (held-out experiments)

| | Exp. 1 | Exp. 2 | Exp. 3 | Exp. 4 | Pooled |
|---|---:|---:|---:|---:|---:|
| ECE, raw | 0.252 | 0.061 | 0.059 | 0.121 | 0.085 |
| ECE, calibrated | 0.237 | 0.166 | 0.314 | 0.165 | 0.156 |
| AURC, random (expected) | 0.474 | 0.306 | 0.252 | 0.231 | 0.300 |
| AURC, raw confidence | 0.393 | 0.301 | 0.147 | 0.278 | 0.277 |
| AURC, IPS | 0.351 | 0.183 | 0.306 | 0.228 | 0.225 |
| Accepted (%) | 75.1 | 52.6 | 47.9 | 75.8 | 64.8 |
| Error, all (%) | 47.4 | 30.6 | 25.2 | 23.1 | 30.0 |
| Error, accepted (%) | 45.7 | 16.5 | **34.2** | 18.9 | 29.0 |
| Error, flagged (%) | 52.7 | 46.2 | **16.8** | 36.3 | 31.9 |
| Balanced accuracy, all | 0.643 | 0.687 | 0.754 | 0.806 | 0.715 |
| Balanced accuracy, accepted | 0.672 | 0.837 | 0.509 | 0.853 | 0.714 |

- Error of accepted cycles falls by 14.1 points (6.6 to 21.0) on experiment 2 and 4.2 (1.4 to 7.0) on experiment 4. The
  change is unclear on experiment 1 (1.7; −2.2 to 4.5). Pooled: 1.0 (−2.4 to 4.2).
- **Experiment 3 breaks down.** The selected Platt map has a slope of 0.053 and assigns nearly the same probability of
  bad to every cycle. Therefore 98.9 % of the decisions "good" are flagged as uncertain and 99.9 % of the decisions "bad"
  are accepted. The run-level interval of the change (−24.3 to 2.0) includes zero. Raw confidence ranks the errors of
  this experiment well.
- Averaged over experiments, IPS (0.267) and raw confidence (0.280) are close; both are below random (0.316).
- Novelty separates a new experiment from unseen runs of the training experiments with an AUROC of 0.52 to 0.84.

The `summary.json` files contain the bootstrap intervals of the original run; they differ slightly from the manuscript's
because of another seed and number of resamples.

## Limitations

- A first signal version with fixed choices (calibrated uncertainty, w = 0.6; `signal_v1_predeclared/`) accepted 64.7 %
  of the cycles with 29.6 % error. After its held-out results had been seen, the source of u and the weight became
  inner-validation choices. No held-out data enter the fit, but the signal results are exploratory.
- The image test split was used twice. Many intervals were computed without correction for multiplicity.
- Calibration ignores localisation and missed defects. Novelty was tested only by proxies.
- The good outcome on images and the mixed one on signals differ in modality, model and dataset at once. This is an
  observation, not a controlled comparison, and neither shows that these methods work in general.
