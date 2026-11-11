import numpy as np
import pandas as pd


def mark_duplicate_representatives(qc_df):
    """
    Keep exactly one representative row from each exact-duplicate group.

    Step 4 already defined duplicate groups conservatively using compound,
    temperature, viscosity and available source/context fields.

    The first row in original dataframe order is retained. Remaining rows in
    the same exact-duplicate group are marked as duplicate extras.
    """
    out = qc_df.copy()

    out["Duplicate_Action"] = "NOT_DUPLICATE"

    duplicate_mask = (
        out["QC_Exact_Duplicate"]
        .fillna(False)
    )

    if not duplicate_mask.any():
        return out

    duplicate_rows = out.loc[
        duplicate_mask,
        ["QC_Duplicate_Group_ID"]
    ].copy()

    duplicate_rows["_Original_Index"] = (
        duplicate_rows.index
    )

    duplicate_rows["_Position_In_Group"] = (
        duplicate_rows
        .groupby(
            "QC_Duplicate_Group_ID",
            sort=False
        )
        .cumcount()
        .add(1)
    )

    representative_index = (
        duplicate_rows.loc[
            duplicate_rows[
                "_Position_In_Group"
            ].eq(1),
            "_Original_Index"
        ]
        .tolist()
    )

    extra_index = (
        duplicate_rows.loc[
            duplicate_rows[
                "_Position_In_Group"
            ].gt(1),
            "_Original_Index"
        ]
        .tolist()
    )

    out.loc[
        representative_index,
        "Duplicate_Action"
    ] = "KEEP_REPRESENTATIVE"

    out.loc[
        extra_index,
        "Duplicate_Action"
    ] = "EXCLUDE_DUPLICATE_EXTRA"

    return out


def assign_modeling_eligibility(qc_df):
    """
    Create the Step-5 modeling eligibility decision.

    Hard exclusions:
    - missing/non-positive T
    - missing/non-positive standardized viscosity
    - unresolved compound identity
    - non-liquid phase
    - duplicate copies beyond the one retained representative

    Hold for review:
    - T >= curated Tc

    Retained:
    - trend-review rows (flag retained)
    - rows with incomplete thermophysical properties
      (feature-set-specific handling is done later)

    IMPORTANT:
    Step 5 does not remove rows from the audit master. It creates a separate
    modeling-eligible dataset.
    """
    out = mark_duplicate_representatives(
        qc_df
    )

    hard_invalid = (
        out["QC_Missing_Temperature"].fillna(False)
        | out["QC_Nonpositive_Temperature"].fillna(False)
        | out["QC_Missing_Viscosity"].fillna(False)
        | out["QC_Nonpositive_Viscosity"].fillna(False)
    )

    identity_unresolved = (
        out["QC_Identity_Unmatched"]
        .fillna(False)
    )

    non_liquid = (
        out["QC_NonLiquid_Phase"]
        .fillna(False)
    )

    duplicate_extra = (
        out["Duplicate_Action"]
        .eq("EXCLUDE_DUPLICATE_EXTRA")
    )

    t_ge_tc = (
        out["QC_T_ge_Tc"]
        .fillna(False)
    )

    out["Modeling_Eligibility"] = "INCLUDE"
    out["Include_In_Model_Final"] = True
    out["Modeling_Exclusion_Reason"] = pd.NA
    out["Modeling_Hold_Reason"] = pd.NA

    # Hard exclusions
    exclusion_reason_map = [
        (
            hard_invalid,
            "Invalid or unresolved temperature/standardized viscosity"
        ),
        (
            identity_unresolved,
            "Compound identity unresolved"
        ),
        (
            non_liquid,
            "Phase is not liquid"
        ),
        (
            duplicate_extra,
            "Exact duplicate extra; one representative retained"
        ),
    ]

    for mask, reason in exclusion_reason_map:
        active = (
            mask
            & out["Modeling_Eligibility"].eq("INCLUDE")
        )

        out.loc[
            active,
            "Modeling_Eligibility"
        ] = "EXCLUDE"

        out.loc[
            active,
            "Include_In_Model_Final"
        ] = False

        out.loc[
            active,
            "Modeling_Exclusion_Reason"
        ] = reason

    # If multiple exclusion reasons occur, preserve all reasons for audit.
    all_reasons = []

    for idx, row in out.iterrows():
        reasons = []

        if bool(hard_invalid.loc[idx]):
            reasons.append(
                "Invalid/missing T or standardized viscosity"
            )

        if bool(identity_unresolved.loc[idx]):
            reasons.append(
                "Unresolved compound identity"
            )

        if bool(non_liquid.loc[idx]):
            reasons.append(
                "Non-liquid phase"
            )

        if bool(duplicate_extra.loc[idx]):
            reasons.append(
                "Exact duplicate extra"
            )

        all_reasons.append(
            "; ".join(reasons)
            if reasons
            else pd.NA
        )

    out["Modeling_Exclusion_Reason"] = (
        all_reasons
    )

    # T >= Tc is not automatically discarded because some records may be
    # high-pressure measurements or Tc may be estimated. Keep them on HOLD.
    hold_mask = (
        out["Modeling_Eligibility"].eq("INCLUDE")
        & t_ge_tc
    )

    out.loc[
        hold_mask,
        "Modeling_Eligibility"
    ] = "HOLD_REVIEW"

    out.loc[
        hold_mask,
        "Include_In_Model_Final"
    ] = False

    out.loc[
        hold_mask,
        "Modeling_Hold_Reason"
    ] = (
        "Measurement temperature >= curated Tc; "
        "requires source/property/pressure review"
    )

    # Explicitly document flags that DO NOT cause exclusion at this stage.
    out["Trend_Review_Retained"] = (
        out["QC_Trend_Review"]
        .fillna(False)
        & out["Modeling_Eligibility"].eq("INCLUDE")
    )

    out["Incomplete_Core_Properties_Retained"] = (
        out["QC_Core_Property_Incomplete"]
        .fillna(False)
        & out["Modeling_Eligibility"].eq("INCLUDE")
    )

    # Pressure is retained for audit; no arbitrary pressure threshold is
    # imposed here.
    out["Reported_Pressure_Available"] = (
        out["Pressure kPa"].notna()
        if "Pressure kPa" in out.columns
        else False
    )

    return out


def create_modeling_eligibility_summary(eligibility_df):
    rows = []

    for status in [
        "INCLUDE",
        "HOLD_REVIEW",
        "EXCLUDE",
    ]:
        rows.append({
            "Metric":
                f"Modeling_Eligibility = {status}",
            "Count": int(
                eligibility_df[
                    "Modeling_Eligibility"
                ].eq(status).sum()
            )
        })

    rows.extend([
        {
            "Metric": "Total rows",
            "Count": int(
                len(eligibility_df)
            )
        },
        {
            "Metric":
                "Unique compounds in INCLUDE dataset",
            "Count": int(
                eligibility_df.loc[
                    eligibility_df[
                        "Modeling_Eligibility"
                    ].eq("INCLUDE"),
                    "Compound_ID"
                ].nunique(dropna=True)
            )
        },
        {
            "Metric":
                "Duplicate representatives retained",
            "Count": int(
                eligibility_df[
                    "Duplicate_Action"
                ].eq(
                    "KEEP_REPRESENTATIVE"
                ).sum()
            )
        },
        {
            "Metric":
                "Duplicate extra rows excluded",
            "Count": int(
                eligibility_df[
                    "Duplicate_Action"
                ].eq(
                    "EXCLUDE_DUPLICATE_EXTRA"
                ).sum()
            )
        },
        {
            "Metric":
                "Trend-review rows retained in INCLUDE",
            "Count": int(
                eligibility_df[
                    "Trend_Review_Retained"
                ].sum()
            )
        },
        {
            "Metric":
                "Incomplete-core-property rows retained in INCLUDE",
            "Count": int(
                eligibility_df[
                    "Incomplete_Core_Properties_Retained"
                ].sum()
            )
        },
        {
            "Metric":
                "Rows with reported pressure",
            "Count": int(
                eligibility_df[
                    "Reported_Pressure_Available"
                ].sum()
            )
        },
    ])

    return pd.DataFrame(rows)


def create_exclusion_reason_summary(eligibility_df):
    excluded = eligibility_df[
        eligibility_df[
            "Modeling_Eligibility"
        ].eq("EXCLUDE")
    ]

    if len(excluded) == 0:
        return pd.DataFrame(
            columns=[
                "Exclusion_Reason",
                "Row_Count"
            ]
        )

    reason_counts = (
        excluded[
            "Modeling_Exclusion_Reason"
        ]
        .fillna("Unspecified")
        .value_counts()
        .rename_axis(
            "Exclusion_Reason"
        )
        .reset_index(
            name="Row_Count"
        )
    )

    return reason_counts


def create_pressure_audit(eligibility_df):
    """
    Pressure is not used as an automatic Step-5 exclusion criterion.

    This table documents the pressure coverage so the later modeling scope can
    explicitly decide whether pressure is modeled, restricted, or treated as
    a sensitivity analysis.
    """
    if "Pressure kPa" not in eligibility_df.columns:
        return pd.DataFrame()

    pressure = (
        eligibility_df[
            "Pressure kPa"
        ]
        .dropna()
    )

    if len(pressure) == 0:
        return pd.DataFrame([
            {
                "Metric":
                    "Rows with reported pressure",
                "Value": 0
            }
        ])

    metrics = [
        {
            "Metric":
                "Rows with reported pressure",
            "Value":
                int(pressure.shape[0])
        },
        {
            "Metric":
                "Minimum reported pressure (kPa)",
            "Value":
                float(pressure.min())
        },
        {
            "Metric":
                "Median reported pressure (kPa)",
            "Value":
                float(pressure.median())
        },
        {
            "Metric":
                "Maximum reported pressure (kPa)",
            "Value":
                float(pressure.max())
        },
        {
            "Metric":
                "Rows with pressure > 200 kPa",
            "Value":
                int(
                    (pressure > 200).sum()
                )
        },
        {
            "Metric":
                "Rows with pressure > 1000 kPa",
            "Value":
                int(
                    (pressure > 1000).sum()
                )
        },
    ]

    return pd.DataFrame(metrics)
