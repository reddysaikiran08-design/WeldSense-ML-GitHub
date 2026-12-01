# Results

Selected, unmodified result summaries (one exception: local paths in `test_metrics.json` were made relative). Item-level
predictions, trained models, logs and diagnostic runs are not distributed.

| Folder | Content |
|---|---|
| `real_data_baselines/` | LOEO results with 14 features |
| `real_data_advanced_features/` | 14 against 46 features, within-run differences |
| `real_data_run_level/` | run, segment and within-run summaries (14 features) |
| `real_data_multiwindow/` | 20 ms blocks, a separate evaluation unit that must not be compared with cycle-level scores |
| `real_data_semi_supervised/` | self-training against supervised training (no meaningful gain) |
| `image_dataset_audit/` | class distribution and split-leakage counts of LoHi-WELD |
| `image_detection/` | held-out test metrics and training summary of the detector |
| `reliability/` | calibration, selective prediction and novelty results of both branches |

"Window" in file names and columns means one 2 ms welding cycle.
