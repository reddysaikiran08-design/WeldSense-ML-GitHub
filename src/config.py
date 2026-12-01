"""Central paths and constants for WeldSense-ML."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"          # reserved for the real dataset (not downloaded automatically)
SAMPLE_DATA_DIR = DATA_DIR / "sample"    # synthetic prototype data lives here
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

SYNTHETIC_DATASET_PATH = SAMPLE_DATA_DIR / "synthetic_welds.npz"
SYNTHETIC_FEATURES_PATH = SAMPLE_DATA_DIR / "synthetic_features.csv"
METRICS_PATH = RESULTS_DIR / "metrics.json"

# Synthetic signal settings
SAMPLE_RATE_HZ = 5_000      # samples per second
DURATION_S = 0.4            # seconds per weld recording
N_WELDS = 800               # number of synthetic welds
GOOD_FRACTION = 0.6         # share of welds generated as Good
LABEL_NOISE = 0.03          # share of labels flipped to mimic inspection errors

RANDOM_SEED = 42
TEST_SIZE = 0.25

LABEL_NAMES = {0: "Good", 1: "Bad"}

# --------------------------------------------------------------------------- real dataset
# NOTE: real-data label encoding differs from the synthetic prototype's LABEL_NAMES above.
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REAL_CSV_PATH = RAW_DATA_DIR / "welding_data.csv"
REAL_FEATURES_PATH = PROCESSED_DATA_DIR / "real_features.parquet"
REAL_REJECTED_ROWS_PATH = PROCESSED_DATA_DIR / "real_features_rejected_rows.csv"
REAL_EXTRACTION_REPORT_PATH = RESULTS_DIR / "real_feature_extraction_report.txt"
REAL_SAMPLE_RATE_HZ = 100_000          # official dataset sampling frequency
REAL_SAMPLES_PER_SIGNAL = 200          # I_000..I_199 and V_000..V_199 -> 2 ms windows
REAL_LABEL_NAMES = {-1: "Unlabelled", 0: "Bad", 1: "Good"}

SYNTHETIC_DISCLAIMER = (
    "SYNTHETIC DATA: every waveform, label and metric in this prototype comes from a "
    "simulated generator. These results do NOT represent real industrial welding performance."
)
