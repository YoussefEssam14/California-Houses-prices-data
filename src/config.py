from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "California_Houses.csv"

RESULTS_DIR = ROOT / "results"
TARGET = "Median_House_Value"
RANDOM_SEED = 42


# Test , train split configs
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15
