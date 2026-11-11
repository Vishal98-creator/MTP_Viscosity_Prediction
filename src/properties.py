import numpy as np
import pandas as pd


PROPERTY_RENAME_MAP = {
    "Critical Temperature, Tc (K)": "Final_Tc_K",
    "Critical Pressure, Pc (MPa)": "Final_Pc_MPa",
    "Normal Boiling Point, NBP (K)": "Final_NBP_K",
    "ΔHvap @ NBP (kJ/mol)": "Final_DeltaHvap_NBP_kJ_mol",
    "Reduced Temperature @ NBP, Tr": "Final_Tr_at_NBP",
    "Reduced Pressure @ NBP, Pr": "Final_Pr_at_NBP",
    "Property Status": "Final_Property_Status",
    "Property Source / Method": "Final_Property_Source_Method",
    "Classification_Reason": "Final_Classification_Reason",
    "Confidence": "Final_Classification_Confidence",
}


CORE_PROPERTY_COLUMNS = [
    "Final_Tc_K",
    "Final_Pc_MPa",
    "Final_NBP_K",
    "Final_DeltaHvap_NBP_kJ_mol",
]


def propagate_curated_properties(
    mapped_measurements,
    compound_master
):
    """
    Attach the curated compound-level thermophysical properties to every
    measurement row by Compound_ID.

    This is a many-measurements-to-one-compound merge. Measurement rows are
    never collapsed.
    """
    if not compound_master["Compound_ID"].is_unique:
        raise ValueError(
            "Compound master contains duplicate Compound_ID values."
        )

    source_columns = (
        ["Compound_ID"]
        + list(PROPERTY_RENAME_MAP.keys())
    )

    property_lookup = (
        compound_master[source_columns]
        .rename(columns=PROPERTY_RENAME_MAP)
        .copy()
    )

    overlapping = [
        column
        for column in property_lookup.columns
        if (
            column != "Compound_ID"
            and column in mapped_measurements.columns
        )
    ]

    if overlapping:
        raise ValueError(
            "These property columns already exist in the mapped dataset: "
            + ", ".join(overlapping)
        )

    integrated = mapped_measurements.merge(
        property_lookup,
        on="Compound_ID",
        how="left",
        validate="many_to_one"
    )

    if len(integrated) != len(mapped_measurements):
        raise AssertionError(
            "Row count changed during property propagation."
        )

    # User-friendly final identity names in the integrated master.
    integrated["Final_CAS"] = integrated["CAS_Final"]
    integrated["Final_SMILES"] = integrated["SMILES_Final"]

    integrated["Core_Property_Missing_Count"] = (
        integrated[CORE_PROPERTY_COLUMNS]
        .isna()
        .sum(axis=1)
    )

    integrated["Core_Property_Status"] = "COMPLETE"

    identity_unmatched = (
        integrated["Compound_ID"].isna()
    )

    partial = (
        ~identity_unmatched
        & integrated[
            "Core_Property_Missing_Count"
        ].between(1, 3)
    )

    all_missing = (
        ~identity_unmatched
        & integrated[
            "Core_Property_Missing_Count"
        ].eq(4)
    )

    integrated.loc[
        partial,
        "Core_Property_Status"
    ] = "PARTIAL"

    integrated.loc[
        all_missing,
        "Core_Property_Status"
    ] = "MISSING_ALL_CORE_PROPERTIES"

    integrated.loc[
        identity_unmatched,
        "Core_Property_Status"
    ] = "IDENTITY_UNMATCHED"

    integrated["Integration_Status"] = (
        "IDENTITY_MATCHED_PROPERTIES_COMPLETE"
    )

    integrated.loc[
        partial,
        "Integration_Status"
    ] = "IDENTITY_MATCHED_PROPERTIES_PARTIAL"

    integrated.loc[
        all_missing,
        "Integration_Status"
    ] = "IDENTITY_MATCHED_PROPERTIES_MISSING_ALL"

    integrated.loc[
        identity_unmatched,
        "Integration_Status"
    ] = "IDENTITY_UNMATCHED"

    return integrated


def create_property_coverage_summary(
    integrated_master
):
    """
    Report property availability at both measurement-row and unique-compound
    levels.
    """
    matched = integrated_master[
        integrated_master["Compound_ID"].notna()
    ].copy()

    rows = []

    for column in CORE_PROPERTY_COLUMNS:
        rows.append({
            "Property": column,

            "Measurement rows available":
                int(matched[column].notna().sum()),

            "Measurement rows missing":
                int(matched[column].isna().sum()),

            "Unique compounds available":
                int(
                    matched.loc[
                        matched[column].notna(),
                        "Compound_ID"
                    ].nunique()
                ),

            "Unique compounds missing":
                int(
                    matched.loc[
                        matched[column].isna(),
                        "Compound_ID"
                    ].nunique()
                ),
        })

    return pd.DataFrame(rows)


def create_missing_core_property_compounds(
    integrated_master
):
    """
    Return one row per mapped compound that is missing at least one of:
    Tc, Pc, NBP/Tb or ΔHvap.
    """
    requested_columns = [
        "Compound_ID",
        "Final_Preferred_Compound_Name",
        "Final_CAS",
        "Final_SMILES",
        "Final_Molecular_Formula",
        "Final_Assigned_Group",
        "Final_Tc_K",
        "Final_Pc_MPa",
        "Final_NBP_K",
        "Final_DeltaHvap_NBP_kJ_mol",
        "Final_Tr_at_NBP",
        "Final_Pr_at_NBP",
        "Final_Property_Status",
        "Final_Property_Source_Method",
        "Core_Property_Missing_Count",
        "Core_Property_Status",
    ]

    columns = [
        column
        for column in requested_columns
        if column in integrated_master.columns
    ]

    missing = (
        integrated_master[
            integrated_master[
                "Compound_ID"
            ].notna()
            &
            integrated_master[
                "Core_Property_Missing_Count"
            ].gt(0)
        ][columns]
        .drop_duplicates(
            subset=["Compound_ID"]
        )
        .sort_values(
            [
                "Core_Property_Missing_Count",
                "Compound_ID"
            ],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    return missing


def check_static_property_consistency(
    integrated_master
):
    """
    Verify that compound-level properties remain constant for every
    measurement row belonging to the same Compound_ID.
    """
    matched = integrated_master[
        integrated_master["Compound_ID"].notna()
    ]

    rows = []

    columns_to_check = (
        CORE_PROPERTY_COLUMNS
        + [
            "Final_Tr_at_NBP",
            "Final_Pr_at_NBP",
        ]
    )

    for column in columns_to_check:
        unique_per_compound = (
            matched
            .groupby("Compound_ID")[column]
            .nunique(dropna=True)
        )

        max_unique = (
            unique_per_compound.max()
            if len(unique_per_compound)
            else 0
        )

        inconsistent_count = int(
            (unique_per_compound > 1).sum()
        )

        rows.append({
            "Column": column,
            "Maximum unique values within one Compound_ID":
                int(max_unique),
            "Inconsistent compounds":
                inconsistent_count,
            "Status":
                "PASS"
                if inconsistent_count == 0
                else "REVIEW"
        })

    return pd.DataFrame(rows)


def create_integration_summary(
    integrated_master
):
    """
    Compact Step-3 integration summary.
    """
    identity_matched = (
        integrated_master["Compound_ID"].notna()
    )

    rows = [
        {
            "Metric": "Total measurement rows",
            "Count": int(len(integrated_master)),
        },
        {
            "Metric": "Identity-matched measurement rows",
            "Count": int(identity_matched.sum()),
        },
        {
            "Metric": "Identity-unmatched measurement rows",
            "Count": int((~identity_matched).sum()),
        },
        {
            "Metric": "Unique mapped compounds",
            "Count": int(
                integrated_master[
                    "Compound_ID"
                ].nunique(dropna=True)
            ),
        },
        {
            "Metric": "Rows with all four core properties",
            "Count": int(
                integrated_master[
                    "Core_Property_Status"
                ].eq("COMPLETE").sum()
            ),
        },
        {
            "Metric": "Rows with partial core properties",
            "Count": int(
                integrated_master[
                    "Core_Property_Status"
                ].eq("PARTIAL").sum()
            ),
        },
        {
            "Metric": "Rows missing all four core properties",
            "Count": int(
                integrated_master[
                    "Core_Property_Status"
                ].eq(
                    "MISSING_ALL_CORE_PROPERTIES"
                ).sum()
            ),
        },
    ]

    return pd.DataFrame(rows)


def order_integrated_master_columns(
    integrated_master
):
    """
    Put the most important final identity, measurement and property columns at
    the beginning while retaining every other original column afterward.
    """
    preferred_order = [
        "Record Id",
        "Compound_ID",

        "Original_Compound_Name",
        "Final_Preferred_Compound_Name",

        "Original_CAS",
        "Final_CAS",
        "CAS_Status",

        "Original_SMILES",
        "Final_SMILES",
        "SMILES_Status",

        "Final_Molecular_Formula",
        "Final_Assigned_Group",
        "Final_Classification_Reason",
        "Final_Classification_Confidence",

        "Temperature K",
        "Pressure kPa",
        "Viscosity Raw Value",
        "Viscosity Raw Unit",
        "Viscosity mPa.s",
        "Viscosity Uncertainty",
        "Uncertainty Unit",
        "Experimental Method",
        "Phase",

        "Final_Tc_K",
        "Final_Pc_MPa",
        "Final_NBP_K",
        "Final_DeltaHvap_NBP_kJ_mol",
        "Final_Tr_at_NBP",
        "Final_Pr_at_NBP",

        "Final_Property_Status",
        "Final_Property_Source_Method",

        "Identity_Match_Method",
        "Identity_Match_Status",

        "Core_Property_Missing_Count",
        "Core_Property_Status",
        "Integration_Status",

        "Reference Full",
        "Publication Year",
        "Source Type",
        "Data Origin",
        "Quality Flag",
        "Include In Model",
    ]

    first = [
        column
        for column in preferred_order
        if column in integrated_master.columns
    ]

    remaining = [
        column
        for column in integrated_master.columns
        if column not in first
    ]

    return integrated_master[
        first + remaining
    ].copy()
