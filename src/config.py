from pathlib import Path

def find_project_root(start=None):
    """Find repository root by locating README.md and requirements.txt."""
    start = Path(start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "README.md").exists() and (candidate / "requirements.txt").exists():
            return candidate
    raise FileNotFoundError(
        "Project root not found. Open/run the notebook from inside the "
        "MTP-Viscosity-Prediction project folder."
    )

PROJECT_ROOT = find_project_root()

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURE_DIR = DATA_DIR / "features"
MODELING_DIR = DATA_DIR / "modeling"

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
AUDIT_DIR = PROJECT_ROOT / "audit"

RAW_VISCOSITY_FILE = RAW_DIR / "viscosity_master_raw.xlsx"
RAW_COMPOUND_FILE = RAW_DIR / "compound_master_raw.xlsx"

# Final identity-corrected compound table created by Notebook 00.
# This is now the authoritative compound-level source of truth.
CORRECTED_COMPOUND_FILE = (
    INTERIM_DIR / "00_compound_master_identity_corrected.csv"
)

VISCOSITY_SHEET = "Master_Dataset"
COMPOUND_SHEET = "Merged_Compounds_Final"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
CORRELATION_THRESHOLD = 0.90
TARGET = "log10_Viscosity"
GROUP_COLUMN = "Compound_ID"

for directory in [
    INTERIM_DIR, PROCESSED_DIR, FEATURE_DIR, MODELING_DIR,
    MODEL_DIR, RESULTS_DIR, AUDIT_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
