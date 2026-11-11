import numpy as np
import pandas as pd


def add_log10_viscosity_target(
    modeling_df,
    viscosity_col="Viscosity mPa.s",
    target_col="log10_Viscosity",
):
    """
    Add log10(viscosity) as the primary MTP-1 modeling target.

    The raw viscosity column is retained unchanged.
    """
    out = modeling_df.copy()

    invalid = (
        out[viscosity_col].isna()
        | (out[viscosity_col] <= 0)
    )

    if invalid.any():
        raise ValueError(
            f"{int(invalid.sum())} rows have missing/non-positive "
            f"{viscosity_col}; Step 6 requires strictly positive viscosity."
        )

    out[target_col] = np.log10(
        out[viscosity_col].astype(float)
    )

    return out


def target_summary(
    df,
    viscosity_col="Viscosity mPa.s",
    target_col="log10_Viscosity",
):
    """
    Summarize raw and transformed target ranges.
    """
    rows = []

    for column, label in [
        (viscosity_col, "Raw viscosity (mPa.s)"),
        (target_col, "log10 viscosity"),
    ]:
        series = df[column].dropna().astype(float)

        rows.append({
            "Target": label,
            "Count": int(series.shape[0]),
            "Minimum": float(series.min()),
            "Q1": float(series.quantile(0.25)),
            "Median": float(series.median()),
            "Mean": float(series.mean()),
            "Q3": float(series.quantile(0.75)),
            "Maximum": float(series.max()),
        })

    return pd.DataFrame(rows)


def target_backtransform_check(
    df,
    viscosity_col="Viscosity mPa.s",
    target_col="log10_Viscosity",
    tolerance=1e-6,
):
    """
    Verify that 10**log10(viscosity) reproduces the retained raw viscosity.
    """
    reconstructed = np.power(
        10.0,
        df[target_col].astype(float)
    )

    original = df[viscosity_col].astype(float)

    absolute_error = np.abs(
        reconstructed - original
    )

    max_abs_error = float(
        absolute_error.max()
    )

    return {
        "Maximum absolute back-transform error": max_abs_error,
        "Tolerance": tolerance,
        "Pass": bool(max_abs_error <= tolerance),
    }


def create_phase6_summary(
    phase6_df,
    target_col="log10_Viscosity",
):
    """
    Final Phase-6 dataset summary.
    """
    rows = [
        {
            "Metric": "Final Phase-6 measurement rows",
            "Count": int(len(phase6_df)),
        },
        {
            "Metric": "Unique compounds",
            "Count": int(
                phase6_df[
                    "Compound_ID"
                ].nunique(dropna=True)
            ),
        },
        {
            "Metric": "Missing Compound_ID",
            "Count": int(
                phase6_df[
                    "Compound_ID"
                ].isna().sum()
            ),
        },
        {
            "Metric": "Missing standardized viscosity",
            "Count": int(
                phase6_df[
                    "Viscosity mPa.s"
                ].isna().sum()
            ),
        },
        {
            "Metric": f"Missing {target_col}",
            "Count": int(
                phase6_df[
                    target_col
                ].isna().sum()
            ),
        },
        {
            "Metric": "Trend-review rows retained",
            "Count": int(
                phase6_df.get(
                    "Trend_Review_Retained",
                    pd.Series(
                        False,
                        index=phase6_df.index
                    )
                ).fillna(False).sum()
            ),
        },
        {
            "Metric": "Rows with incomplete core properties retained",
            "Count": int(
                phase6_df.get(
                    "Incomplete_Core_Properties_Retained",
                    pd.Series(
                        False,
                        index=phase6_df.index
                    )
                ).fillna(False).sum()
            ),
        },
    ]

    return pd.DataFrame(rows)
