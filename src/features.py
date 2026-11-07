import numpy as np
import pandas as pd

def add_temperature_features(
    df,
    temperature_col="Temperature K",
    tc_col="Critical Temperature, Tc (K)",
    tb_col="Normal Boiling Point, NBP (K)",
):
    out = df.copy()
    out["Inverse_Temperature"] = 1.0 / out[temperature_col]

    if tc_col in out.columns:
        out["Reduced_Temperature_Tr"] = out[temperature_col] / out[tc_col]
        out["One_Minus_Tr"] = 1.0 - out["Reduced_Temperature_Tr"]

    if tb_col in out.columns:
        out["T_over_Tb"] = out[temperature_col] / out[tb_col]

    return out
