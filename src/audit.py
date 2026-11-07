import pandas as pd

def dataset_summary(df, name="Dataset"):
    """Return a compact dataframe-level audit."""
    return {
        "dataset": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
    }

def missing_summary(df):
    """Return missing-value counts and percentages."""
    out = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
    })
    return out.sort_values("missing_count", ascending=False)
