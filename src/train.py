"""End-to-end training pipeline on SYNTHETIC data.

Usage (from project root):
    python -m src.train               # reuse existing synthetic dataset if present
    python -m src.train --regenerate  # regenerate the synthetic dataset first
"""

from __future__ import annotations

import argparse

from src import config
from src.features import extract_features
from src.models import save_artifacts, train_and_evaluate
from src.synthetic_data import generate_dataset, load_dataset, save_dataset


def run_pipeline(regenerate: bool = False, verbose: bool = True) -> dict:
    if regenerate or not config.SYNTHETIC_DATASET_PATH.exists():
        ds = generate_dataset()
        save_dataset(ds)
        if verbose:
            print(f"[SYNTHETIC] Generated {len(ds['label'])} welds -> {config.SYNTHETIC_DATASET_PATH}")
    else:
        ds = load_dataset()
        if verbose:
            print(f"[SYNTHETIC] Loaded existing dataset {config.SYNTHETIC_DATASET_PATH}")

    X = extract_features(ds["current"], ds["voltage"], int(ds["sample_rate"]))
    y = ds["label"]

    table = X.copy()
    table["label"] = [config.LABEL_NAMES[int(v)] for v in y]
    table["defect"] = ds["defect"]
    table.to_csv(config.SYNTHETIC_FEATURES_PATH, index_label="weld_id")

    models, report = train_and_evaluate(X, y)
    save_artifacts(models, report)

    if verbose:
        print("\n" + "=" * 72)
        print(config.SYNTHETIC_DISCLAIMER)
        print("=" * 72)
        print(f"Train: {report['n_train']}  Test: {report['n_test']}  (positive class = Bad)\n")
        for name, m in report["models"].items():
            cm = m["confusion_matrix"]
            print(f"{name}")
            print(f"  accuracy={m['accuracy']:.3f}  precision={m['precision']:.3f}  "
                  f"recall={m['recall']:.3f}  f1={m['f1']:.3f}")
            print("  confusion matrix (rows=actual, cols=predicted) [Good, Bad]")
            print(f"    Good  {cm[0][0]:4d} {cm[0][1]:4d}")
            print(f"    Bad   {cm[1][0]:4d} {cm[1][1]:4d}\n")
        print(f"Saved models to {config.MODELS_DIR}")
        print(f"Saved metrics to {config.METRICS_PATH}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WeldSense-ML models on synthetic data.")
    parser.add_argument("--regenerate", action="store_true", help="regenerate the synthetic dataset")
    args = parser.parse_args()
    run_pipeline(regenerate=args.regenerate)


if __name__ == "__main__":
    main()
