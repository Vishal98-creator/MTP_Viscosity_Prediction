import pandas as pd
import numpy as np
import re

def clean_text(series):
    return (
        series.astype("string")
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    )

def normalize_cas(series):
    """Conservative CAS normalization: trim whitespace only."""
    return clean_text(series)

def normalize_name(series):
    """Standardize names for exact fallback matching; not fuzzy matching."""
    return (
        clean_text(series)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

def normalize_smiles(series):
    """Trim canonical SMILES strings. Do not recanonicalize here."""
    return clean_text(series)

def assign_compound_ids(compound_df, prefix="CMPD"):
    """Assign stable IDs after the compound master ordering has been frozen."""
    out = compound_df.reset_index(drop=True).copy()
    out["Compound_ID"] = [
        f"{prefix}_{i:04d}" for i in range(1, len(out) + 1)
    ]
    return out
