"""Trust-aware reliability layer for WeldSense-ML (shared by the signal and image branches).

Modules
  metrics      calibration metrics (ECE, Brier, NLL, reliability tables) and selective-prediction
               metrics (risk-coverage curves, AURC, policy operating points)
  calibration  post-hoc probability calibration (temperature, Platt, per-class Platt, isotonic)
  novelty      feature-space novelty scores (Mahalanobis with Ledoit-Wolf shrinkage; kNN baseline)
  policy       transparent review policy: Inspection Priority Score and the four result states
  signal_experiment / image_experiment
               the reproducible reliability experiments that fit everything on validation data only
               and write results/reliability/

The two branches use unrelated, unpaired datasets; nothing here combines them.
"""
