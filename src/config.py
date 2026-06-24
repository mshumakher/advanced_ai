from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00212/vertebral_column_data.zip"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"

ZIP_FILE = RAW_DATA_DIR / "vertebral_column_data.zip"
ARFF_FILE = RAW_DATA_DIR / "column_2C_weka.arff"
PROCESSED_FILE = PROCESSED_DATA_DIR / "vertebral_column_processed.csv"
BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"

RANDOM_STATE = 42
TARGET_COLUMN = "class"

FEATURE_COLUMNS = [
    "pelvic_incidence",
    "pelvic_tilt",
    "lumbar_lordosis_angle",
    "sacral_slope",
    "pelvic_radius",
    "degree_spondylolisthesis",
]

ENGINEERED_FEATURES = [
    "pelvic_incidence_to_radius",
    "lordosis_minus_tilt",
    "slope_radius_interaction",
]


def ensure_directories() -> None:
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

