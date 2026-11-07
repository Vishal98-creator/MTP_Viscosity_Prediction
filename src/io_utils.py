import pandas as pd
from .config import (
    RAW_VISCOSITY_FILE, RAW_COMPOUND_FILE,
    VISCOSITY_SHEET, COMPOUND_SHEET
)

def load_raw_viscosity():
    """Load the raw experimental viscosity measurement sheet."""
    return pd.read_excel(RAW_VISCOSITY_FILE, sheet_name=VISCOSITY_SHEET)

def load_raw_compounds():
    """Load the curated unique-compound master sheet."""
    return pd.read_excel(RAW_COMPOUND_FILE, sheet_name=COMPOUND_SHEET)
