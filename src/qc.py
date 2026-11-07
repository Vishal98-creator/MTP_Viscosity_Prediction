import numpy as np
import pandas as pd

def add_basic_qc_flags(
    df,
    temperature_col="Temperature K",
    viscosity_col="Viscosity mPa.s",
):
    out = df.copy()
    out["QC_Missing_Temperature"] = out[temperature_col].isna()
    out["QC_Invalid_Temperature"] = out[temperature_col].notna() & (out[temperature_col] <= 0)
    out["QC_Missing_Viscosity"] = out[viscosity_col].isna()
    out["QC_Invalid_Viscosity"] = out[viscosity_col].notna() & (out[viscosity_col] <= 0)

    hard_fail = (
        out["QC_Missing_Temperature"]
        | out["QC_Invalid_Temperature"]
        | out["QC_Missing_Viscosity"]
        | out["QC_Invalid_Viscosity"]
    )
    out["QC_Basic_Status"] = np.where(hard_fail, "EXCLUDE", "PASS")
    return out

def add_log_target(df, viscosity_col="Viscosity mPa.s", target_col="log10_Viscosity"):
    out = df.copy()
    valid = out[viscosity_col].notna() & (out[viscosity_col] > 0)
    out[target_col] = np.nan
    out.loc[valid, target_col] = np.log10(out.loc[valid, viscosity_col])
    return out
