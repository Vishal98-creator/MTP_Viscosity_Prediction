
from __future__ import annotations

import numpy as np
import pandas as pd


def get_rdkit_descriptor_columns(
    descriptor_matrix,
    id_col="Compound_ID",
):
    """
    Return descriptor columns from the Notebook-03 handoff matrix.

    Expected structure:
        Compound_ID + numeric RDKit descriptor columns
    """
    if id_col not in descriptor_matrix.columns:
        raise KeyError(
            f"Descriptor matrix is missing required ID column: {id_col}"
        )

    descriptor_columns = [
        column
        for column in descriptor_matrix.columns
        if column != id_col
    ]

    if not descriptor_columns:
        raise ValueError(
            "No RDKit descriptor columns were found."
        )

    return descriptor_columns


def validate_feature_engineering_inputs(
    phase6_df,
    descriptor_matrix,
    expected_measurement_rows=10202,
    expected_unique_compounds=1276,
    expected_descriptor_count=217,
    id_col="Compound_ID",
    target_col="log10_Viscosity",
):
    """
    Validate Notebook-04 Part-1 inputs before any merge.

    This function does not modify either input table.
    """
    if id_col not in phase6_df.columns:
        raise KeyError(
            f"Phase-6 dataset is missing {id_col}."
        )

    if target_col not in phase6_df.columns:
        raise KeyError(
            f"Phase-6 dataset is missing target column {target_col}."
        )

    descriptor_columns = get_rdkit_descriptor_columns(
        descriptor_matrix,
        id_col=id_col,
    )

    phase6_ids = set(
        phase6_df[
            id_col
        ]
        .dropna()
        .astype(str)
    )

    descriptor_ids = set(
        descriptor_matrix[
            id_col
        ]
        .dropna()
        .astype(str)
    )

    missing_descriptor_ids = sorted(
        phase6_ids - descriptor_ids
    )

    extra_descriptor_ids = sorted(
        descriptor_ids - phase6_ids
    )

    duplicate_descriptor_ids = int(
        descriptor_matrix[
            id_col
        ]
        .duplicated()
        .sum()
    )

    non_numeric_descriptor_columns = [
        column
        for column in descriptor_columns
        if not pd.api.types.is_numeric_dtype(
            descriptor_matrix[
                column
            ]
        )
    ]

    checks = pd.DataFrame([
        {
            "Check":
                "Phase-6 measurement rows",
            "Observed":
                len(phase6_df),
            "Expected":
                expected_measurement_rows,
            "Pass":
                len(phase6_df)
                == expected_measurement_rows,
        },
        {
            "Check":
                "Phase-6 unique Compound_ID",
            "Observed":
                len(phase6_ids),
            "Expected":
                expected_unique_compounds,
            "Pass":
                len(phase6_ids)
                == expected_unique_compounds,
        },
        {
            "Check":
                "Descriptor rows",
            "Observed":
                len(descriptor_matrix),
            "Expected":
                expected_unique_compounds,
            "Pass":
                len(descriptor_matrix)
                == expected_unique_compounds,
        },
        {
            "Check":
                "Descriptor unique Compound_ID",
            "Observed":
                len(descriptor_ids),
            "Expected":
                expected_unique_compounds,
            "Pass":
                len(descriptor_ids)
                == expected_unique_compounds,
        },
        {
            "Check":
                "Duplicate descriptor Compound_ID rows",
            "Observed":
                duplicate_descriptor_ids,
            "Expected":
                0,
            "Pass":
                duplicate_descriptor_ids == 0,
        },
        {
            "Check":
                "Phase-6 IDs missing descriptor row",
            "Observed":
                len(missing_descriptor_ids),
            "Expected":
                0,
            "Pass":
                len(missing_descriptor_ids) == 0,
        },
        {
            "Check":
                "Descriptor IDs absent from Phase-6",
            "Observed":
                len(extra_descriptor_ids),
            "Expected":
                0,
            "Pass":
                len(extra_descriptor_ids) == 0,
        },
        {
            "Check":
                "RDKit descriptor columns",
            "Observed":
                len(descriptor_columns),
            "Expected":
                expected_descriptor_count,
            "Pass":
                len(descriptor_columns)
                == expected_descriptor_count,
        },
        {
            "Check":
                "Non-numeric descriptor columns",
            "Observed":
                len(non_numeric_descriptor_columns),
            "Expected":
                0,
            "Pass":
                len(non_numeric_descriptor_columns) == 0,
        },
        {
            "Check":
                "Missing Compound_ID in Phase-6",
            "Observed":
                int(
                    phase6_df[
                        id_col
                    ]
                    .isna()
                    .sum()
                ),
            "Expected":
                0,
            "Pass":
                phase6_df[
                    id_col
                ]
                .isna()
                .sum()
                == 0,
        },
        {
            "Check":
                "Missing Compound_ID in descriptor matrix",
            "Observed":
                int(
                    descriptor_matrix[
                        id_col
                    ]
                    .isna()
                    .sum()
                ),
            "Expected":
                0,
            "Pass":
                descriptor_matrix[
                    id_col
                ]
                .isna()
                .sum()
                == 0,
        },
    ])

    mismatch_rows = []

    for compound_id in missing_descriptor_ids:
        mismatch_rows.append({
            "Compound_ID":
                compound_id,
            "Mismatch_Type":
                "PHASE6_ID_MISSING_DESCRIPTOR",
        })

    for compound_id in extra_descriptor_ids:
        mismatch_rows.append({
            "Compound_ID":
                compound_id,
            "Mismatch_Type":
                "DESCRIPTOR_ID_NOT_IN_PHASE6",
        })

    mismatch_audit = pd.DataFrame(
        mismatch_rows,
        columns=[
            "Compound_ID",
            "Mismatch_Type",
        ],
    )

    return (
        checks,
        mismatch_audit,
        descriptor_columns,
    )


def merge_measurements_with_rdkit_descriptors(
    phase6_df,
    descriptor_matrix,
    descriptor_columns,
    id_col="Compound_ID",
):
    """
    Merge static RDKit descriptors into every measurement row.

    Relationship:
        many measurement rows -> one descriptor row

    The original measurement-row order is preserved.
    """
    collisions = sorted(
        set(descriptor_columns)
        & set(phase6_df.columns)
    )

    if collisions:
        raise ValueError(
            "Descriptor-column name collision with Phase-6 dataset: "
            + ", ".join(collisions)
        )

    measurement = phase6_df.copy()

    measurement[
        "_FeatureEngineering_Row_Order"
    ] = np.arange(
        len(measurement),
        dtype=int,
    )

    merged = measurement.merge(
        descriptor_matrix[
            [
                id_col,
                *descriptor_columns,
            ]
        ],
        on=id_col,
        how="left",
        validate="many_to_one",
        indicator="_Descriptor_Merge_Status",
    )

    merged = (
        merged.sort_values(
            "_FeatureEngineering_Row_Order"
        )
        .reset_index(drop=True)
    )

    return merged


def validate_descriptor_merge(
    phase6_df,
    merged_df,
    descriptor_columns,
    expected_measurement_rows=10202,
    expected_unique_compounds=1276,
    id_col="Compound_ID",
    target_col="log10_Viscosity",
):
    """
    Verify that descriptor merging did not alter measurement identity or target data.
    """
    if len(phase6_df) != len(merged_df):
        row_count_preserved = False
    else:
        row_count_preserved = True

    all_rows_matched = (
        merged_df[
            "_Descriptor_Merge_Status"
        ]
        .eq("both")
        .all()
    )

    target_original = pd.to_numeric(
        phase6_df[
            target_col
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    target_merged = pd.to_numeric(
        merged_df[
            target_col
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    target_unchanged = (
        len(target_original)
        == len(target_merged)
        and np.allclose(
            target_original,
            target_merged,
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
    )

    id_sequence_unchanged = (
        phase6_df[
            id_col
        ]
        .astype(str)
        .reset_index(drop=True)
        .equals(
            merged_df[
                id_col
            ]
            .astype(str)
            .reset_index(drop=True)
        )
    )

    record_id_unchanged = True

    if (
        "Record Id" in phase6_df.columns
        and "Record Id" in merged_df.columns
    ):
        record_id_unchanged = (
            phase6_df[
                "Record Id"
            ]
            .reset_index(drop=True)
            .equals(
                merged_df[
                    "Record Id"
                ]
                .reset_index(drop=True)
            )
        )

    checks = pd.DataFrame([
        {
            "Check":
                "Merged measurement rows",
            "Observed":
                len(merged_df),
            "Expected":
                expected_measurement_rows,
            "Pass":
                len(merged_df)
                == expected_measurement_rows,
        },
        {
            "Check":
                "Unique Compound_ID after merge",
            "Observed":
                merged_df[
                    id_col
                ].nunique(
                    dropna=True
                ),
            "Expected":
                expected_unique_compounds,
            "Pass":
                merged_df[
                    id_col
                ].nunique(
                    dropna=True
                )
                == expected_unique_compounds,
        },
        {
            "Check":
                "Row count preserved",
            "Observed":
                bool(
                    row_count_preserved
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    row_count_preserved
                ),
        },
        {
            "Check":
                "All rows matched to descriptor table",
            "Observed":
                bool(
                    all_rows_matched
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    all_rows_matched
                ),
        },
        {
            "Check":
                "Compound_ID row sequence unchanged",
            "Observed":
                bool(
                    id_sequence_unchanged
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    id_sequence_unchanged
                ),
        },
        {
            "Check":
                "Record Id row sequence unchanged",
            "Observed":
                bool(
                    record_id_unchanged
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    record_id_unchanged
                ),
        },
        {
            "Check":
                "Target log10_Viscosity unchanged",
            "Observed":
                bool(
                    target_unchanged
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    target_unchanged
                ),
        },
        {
            "Check":
                "Descriptor columns appended",
            "Observed":
                sum(
                    column in merged_df.columns
                    for column in descriptor_columns
                ),
            "Expected":
                len(descriptor_columns),
            "Pass":
                all(
                    column in merged_df.columns
                    for column in descriptor_columns
                ),
        },
    ])

    unmatched_rows = (
        merged_df[
            ~merged_df[
                "_Descriptor_Merge_Status"
            ].eq("both")
        ]
        .copy()
    )

    return (
        checks,
        unmatched_rows,
    )


def create_descriptor_static_consistency_audit(
    merged_df,
    descriptor_columns,
    id_col="Compound_ID",
):
    """
    Confirm that each descriptor is static within a Compound_ID after expansion
    from 1,276 compound rows to 10,202 measurement rows.

    Only inconsistencies are returned.
    """
    audit_rows = []

    for descriptor_name in descriptor_columns:
        counts = (
            merged_df.groupby(
                id_col,
                dropna=False,
            )[descriptor_name]
            .nunique(
                dropna=False
            )
        )

        inconsistent = counts[
            counts > 1
        ]

        for compound_id, unique_count in inconsistent.items():
            audit_rows.append({
                "Compound_ID":
                    compound_id,
                "Descriptor_Name":
                    descriptor_name,
                "Unique_Value_Count":
                    int(
                        unique_count
                    ),
            })

    return pd.DataFrame(
        audit_rows,
        columns=[
            "Compound_ID",
            "Descriptor_Name",
            "Unique_Value_Count",
        ],
    )


def create_descriptor_missingness_after_merge(
    merged_df,
    descriptor_columns,
):
    """
    Audit NaN / +/-inf cells after static descriptors are repeated across
    measurement rows.

    Nothing is imputed here.
    """
    rows = []

    for descriptor_name in descriptor_columns:
        values = pd.to_numeric(
            merged_df[
                descriptor_name
            ],
            errors="coerce",
        )

        array = values.to_numpy(
            dtype=float
        )

        nan_count = int(
            np.isnan(
                array
            ).sum()
        )

        positive_infinity_count = int(
            np.isposinf(
                array
            ).sum()
        )

        negative_infinity_count = int(
            np.isneginf(
                array
            ).sum()
        )

        nonfinite_count = (
            nan_count
            + positive_infinity_count
            + negative_infinity_count
        )

        rows.append({
            "Descriptor_Name":
                descriptor_name,
            "NaN_Count":
                nan_count,
            "Positive_Infinity_Count":
                positive_infinity_count,
            "Negative_Infinity_Count":
                negative_infinity_count,
            "Nonfinite_Count":
                nonfinite_count,
            "Nonfinite_Percent":
                (
                    100.0
                    * nonfinite_count
                    / len(merged_df)
                    if len(merged_df)
                    else 0.0
                ),
        })

    return (
        pd.DataFrame(
            rows
        )
        .sort_values(
            [
                "Nonfinite_Count",
                "Descriptor_Name",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )


def create_feature_engineering_part1_summary(
    phase6_df,
    descriptor_matrix,
    merged_df,
    descriptor_columns,
    descriptor_missingness_after_merge,
    static_consistency_audit,
):
    """
    Compact Notebook-04 Part-1 summary.
    """
    nonfinite_descriptor_columns = int(
        (
            descriptor_missingness_after_merge[
                "Nonfinite_Count"
            ]
            > 0
        ).sum()
    )

    total_nonfinite_cells = int(
        descriptor_missingness_after_merge[
            "Nonfinite_Count"
        ].sum()
    )

    return pd.DataFrame([
        {
            "Metric":
                "Phase-6 measurement rows",
            "Value":
                len(
                    phase6_df
                ),
        },
        {
            "Metric":
                "Phase-6 unique compounds",
            "Value":
                phase6_df[
                    "Compound_ID"
                ].nunique(
                    dropna=True
                ),
        },
        {
            "Metric":
                "Descriptor rows before merge",
            "Value":
                len(
                    descriptor_matrix
                ),
        },
        {
            "Metric":
                "RDKit descriptor columns",
            "Value":
                len(
                    descriptor_columns
                ),
        },
        {
            "Metric":
                "Rows after descriptor merge",
            "Value":
                len(
                    merged_df
                ),
        },
        {
            "Metric":
                "Unique compounds after descriptor merge",
            "Value":
                merged_df[
                    "Compound_ID"
                ].nunique(
                    dropna=True
                ),
        },
        {
            "Metric":
                "Descriptor columns with >=1 nonfinite measurement-level cell",
            "Value":
                nonfinite_descriptor_columns,
        },
        {
            "Metric":
                "Nonfinite descriptor cells after measurement-level expansion",
            "Value":
                total_nonfinite_cells,
        },
        {
            "Metric":
                "Static descriptor inconsistency rows",
            "Value":
                len(
                    static_consistency_audit
                ),
        },
        {
            "Metric":
                "Engineered thermodynamic features created in Part 1",
            "Value":
                0,
        },
        {
            "Metric":
                "Rows removed in Part 1",
            "Value":
                0,
        },
    ])



ENGINEERED_THERMODYNAMIC_FEATURES = [
    "FE_Inv_T_K_inv",
    "FE_T_over_Tc",
    "FE_One_Minus_T_over_Tc",
    "FE_T_over_NBP",
]


def validate_thermodynamic_feature_sources(
    df,
    temperature_col="Temperature K",
    tc_col="Final_Tc_K",
    nbp_col="Final_NBP_K",
):
    """
    Validate source columns needed for deterministic temperature/thermodynamic
    feature engineering.

    Missing Tc/NBP values are allowed and are carried forward as NaN in the
    corresponding engineered features.

    Non-positive temperatures or non-positive available denominators are treated
    as invalid because ratios/inverse temperature would be physically undefined.
    """
    required = [
        temperature_col,
        tc_col,
        nbp_col,
    ]

    missing_columns = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            "Missing thermodynamic source columns: "
            + ", ".join(missing_columns)
        )

    rows = []

    for column in required:
        values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        missing_count = int(
            values.isna().sum()
        )

        nonpositive_count = int(
            (
                values.notna()
                & (values <= 0)
            ).sum()
        )

        finite_values = values[
            values.notna()
            & np.isfinite(
                values.to_numpy(
                    dtype=float
                )
            )
        ]

        rows.append({
            "Source_Column":
                column,
            "Missing_Count":
                missing_count,
            "Nonpositive_Count":
                nonpositive_count,
            "Finite_Minimum":
                (
                    float(
                        finite_values.min()
                    )
                    if not finite_values.empty
                    else np.nan
                ),
            "Finite_Maximum":
                (
                    float(
                        finite_values.max()
                    )
                    if not finite_values.empty
                    else np.nan
                ),
        })

    audit = pd.DataFrame(
        rows
    )

    invalid_temperature = (
        pd.to_numeric(
            df[temperature_col],
            errors="coerce",
        )
        .le(0)
        .fillna(False)
        .sum()
    )

    invalid_tc = (
        pd.to_numeric(
            df[tc_col],
            errors="coerce",
        )
        .le(0)
        .fillna(False)
        .sum()
    )

    invalid_nbp = (
        pd.to_numeric(
            df[nbp_col],
            errors="coerce",
        )
        .le(0)
        .fillna(False)
        .sum()
    )

    if invalid_temperature:
        raise ValueError(
            "Non-positive measurement temperatures were found."
        )

    if invalid_tc:
        raise ValueError(
            "Non-positive available critical temperatures were found."
        )

    if invalid_nbp:
        raise ValueError(
            "Non-positive available normal boiling points were found."
        )

    return audit


def engineer_temperature_thermodynamic_features(
    df,
    temperature_col="Temperature K",
    tc_col="Final_Tc_K",
    nbp_col="Final_NBP_K",
):
    """
    Create deterministic physics-based features.

    Features
    --------
    FE_Inv_T_K_inv
        1 / T

    FE_T_over_Tc
        Measurement reduced temperature, T / Tc

    FE_One_Minus_T_over_Tc
        1 - T/Tc

    FE_T_over_NBP
        Measurement temperature relative to normal boiling point, T / NBP

    Notes
    -----
    - Existing Final_Tr_at_NBP is NOT used here.
      It is a static compound property based on NBP/Tc.
    - No imputation, scaling, encoding, or statistical fitting is performed.
    """
    out = df.copy()

    temperature = pd.to_numeric(
        out[temperature_col],
        errors="coerce",
    )

    tc = pd.to_numeric(
        out[tc_col],
        errors="coerce",
    )

    nbp = pd.to_numeric(
        out[nbp_col],
        errors="coerce",
    )

    valid_temperature = (
        temperature.notna()
        & np.isfinite(
            temperature.to_numpy(
                dtype=float
            )
        )
        & (temperature > 0)
    )

    valid_tc = (
        tc.notna()
        & np.isfinite(
            tc.to_numpy(
                dtype=float
            )
        )
        & (tc > 0)
    )

    valid_nbp = (
        nbp.notna()
        & np.isfinite(
            nbp.to_numpy(
                dtype=float
            )
        )
        & (nbp > 0)
    )

    out[
        "FE_Inv_T_K_inv"
    ] = np.where(
        valid_temperature,
        1.0 / temperature,
        np.nan,
    )

    valid_t_tc = (
        valid_temperature
        & valid_tc
    )

    out[
        "FE_T_over_Tc"
    ] = np.where(
        valid_t_tc,
        temperature / tc,
        np.nan,
    )

    out[
        "FE_One_Minus_T_over_Tc"
    ] = np.where(
        valid_t_tc,
        1.0 - (temperature / tc),
        np.nan,
    )

    valid_t_nbp = (
        valid_temperature
        & valid_nbp
    )

    out[
        "FE_T_over_NBP"
    ] = np.where(
        valid_t_nbp,
        temperature / nbp,
        np.nan,
    )

    return out


def create_engineered_feature_formula_checks(
    source_df,
    engineered_df,
    descriptor_columns=None,
    temperature_col="Temperature K",
    tc_col="Final_Tc_K",
    nbp_col="Final_NBP_K",
    target_col="log10_Viscosity",
    id_col="Compound_ID",
    expected_measurement_rows=10202,
    expected_unique_compounds=1276,
):
    """
    Verify deterministic feature formulas and confirm that existing data was not
    altered during Part 2.
    """
    temperature = pd.to_numeric(
        engineered_df[
            temperature_col
        ],
        errors="coerce",
    )

    tc = pd.to_numeric(
        engineered_df[
            tc_col
        ],
        errors="coerce",
    )

    nbp = pd.to_numeric(
        engineered_df[
            nbp_col
        ],
        errors="coerce",
    )

    inv_t = pd.to_numeric(
        engineered_df[
            "FE_Inv_T_K_inv"
        ],
        errors="coerce",
    )

    t_over_tc = pd.to_numeric(
        engineered_df[
            "FE_T_over_Tc"
        ],
        errors="coerce",
    )

    one_minus_tr = pd.to_numeric(
        engineered_df[
            "FE_One_Minus_T_over_Tc"
        ],
        errors="coerce",
    )

    t_over_nbp = pd.to_numeric(
        engineered_df[
            "FE_T_over_NBP"
        ],
        errors="coerce",
    )

    valid_t = (
        temperature.notna()
        & (temperature > 0)
    )

    valid_tc = (
        temperature.notna()
        & tc.notna()
        & (temperature > 0)
        & (tc > 0)
    )

    valid_nbp = (
        temperature.notna()
        & nbp.notna()
        & (temperature > 0)
        & (nbp > 0)
    )

    inv_t_formula_pass = np.allclose(
        inv_t.loc[
            valid_t
        ].to_numpy(
            dtype=float
        ),
        (
            1.0
            / temperature.loc[
                valid_t
            ]
        ).to_numpy(
            dtype=float
        ),
        rtol=1e-12,
        atol=1e-15,
        equal_nan=True,
    )

    t_over_tc_formula_pass = np.allclose(
        t_over_tc.loc[
            valid_tc
        ].to_numpy(
            dtype=float
        ),
        (
            temperature.loc[
                valid_tc
            ]
            / tc.loc[
                valid_tc
            ]
        ).to_numpy(
            dtype=float
        ),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    one_minus_formula_pass = np.allclose(
        one_minus_tr.loc[
            valid_tc
        ].to_numpy(
            dtype=float
        ),
        (
            1.0
            - t_over_tc.loc[
                valid_tc
            ]
        ).to_numpy(
            dtype=float
        ),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    t_over_nbp_formula_pass = np.allclose(
        t_over_nbp.loc[
            valid_nbp
        ].to_numpy(
            dtype=float
        ),
        (
            temperature.loc[
                valid_nbp
            ]
            / nbp.loc[
                valid_nbp
            ]
        ).to_numpy(
            dtype=float
        ),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    reduced_temperature_identity_pass = np.allclose(
        (
            t_over_tc.loc[
                valid_tc
            ]
            + one_minus_tr.loc[
                valid_tc
            ]
        ).to_numpy(
            dtype=float
        ),
        np.ones(
            int(
                valid_tc.sum()
            )
        ),
        rtol=1e-12,
        atol=1e-12,
    )

    target_original = pd.to_numeric(
        source_df[
            target_col
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    target_engineered = pd.to_numeric(
        engineered_df[
            target_col
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    target_unchanged = (
        len(
            target_original
        )
        == len(
            target_engineered
        )
        and np.allclose(
            target_original,
            target_engineered,
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
    )

    id_sequence_unchanged = (
        source_df[
            id_col
        ]
        .astype(str)
        .reset_index(
            drop=True
        )
        .equals(
            engineered_df[
                id_col
            ]
            .astype(str)
            .reset_index(
                drop=True
            )
        )
    )

    descriptors_unchanged = True

    if descriptor_columns:
        for descriptor_name in descriptor_columns:
            before = pd.to_numeric(
                source_df[
                    descriptor_name
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            )

            after = pd.to_numeric(
                engineered_df[
                    descriptor_name
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            )

            if not np.allclose(
                before,
                after,
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            ):
                descriptors_unchanged = False
                break

    checks = pd.DataFrame([
        {
            "Check":
                "Measurement row count",
            "Observed":
                len(
                    engineered_df
                ),
            "Expected":
                expected_measurement_rows,
            "Pass":
                len(
                    engineered_df
                )
                == expected_measurement_rows,
        },
        {
            "Check":
                "Unique Compound_ID count",
            "Observed":
                engineered_df[
                    id_col
                ].nunique(
                    dropna=True
                ),
            "Expected":
                expected_unique_compounds,
            "Pass":
                engineered_df[
                    id_col
                ].nunique(
                    dropna=True
                )
                == expected_unique_compounds,
        },
        {
            "Check":
                "1/T formula",
            "Observed":
                bool(
                    inv_t_formula_pass
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    inv_t_formula_pass
                ),
        },
        {
            "Check":
                "T/Tc formula",
            "Observed":
                bool(
                    t_over_tc_formula_pass
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    t_over_tc_formula_pass
                ),
        },
        {
            "Check":
                "1-T/Tc formula",
            "Observed":
                bool(
                    one_minus_formula_pass
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    one_minus_formula_pass
                ),
        },
        {
            "Check":
                "T/NBP formula",
            "Observed":
                bool(
                    t_over_nbp_formula_pass
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    t_over_nbp_formula_pass
                ),
        },
        {
            "Check":
                "(T/Tc) + (1-T/Tc) = 1",
            "Observed":
                bool(
                    reduced_temperature_identity_pass
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    reduced_temperature_identity_pass
                ),
        },
        {
            "Check":
                "Compound_ID row sequence unchanged",
            "Observed":
                bool(
                    id_sequence_unchanged
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    id_sequence_unchanged
                ),
        },
        {
            "Check":
                "Target log10_Viscosity unchanged",
            "Observed":
                bool(
                    target_unchanged
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    target_unchanged
                ),
        },
        {
            "Check":
                "RDKit descriptor values unchanged",
            "Observed":
                bool(
                    descriptors_unchanged
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    descriptors_unchanged
                ),
        },
    ])

    return checks


def create_engineered_feature_missingness_summary(
    df,
    engineered_feature_columns=None,
):
    """
    Summarize finite / missing / +/-inf values for the engineered features.
    """
    if engineered_feature_columns is None:
        engineered_feature_columns = (
            ENGINEERED_THERMODYNAMIC_FEATURES
        )

    rows = []

    for feature_name in engineered_feature_columns:
        values = pd.to_numeric(
            df[
                feature_name
            ],
            errors="coerce",
        )

        array = values.to_numpy(
            dtype=float
        )

        nan_count = int(
            np.isnan(
                array
            ).sum()
        )

        positive_infinity_count = int(
            np.isposinf(
                array
            ).sum()
        )

        negative_infinity_count = int(
            np.isneginf(
                array
            ).sum()
        )

        finite_count = int(
            np.isfinite(
                array
            ).sum()
        )

        rows.append({
            "Feature_Name":
                feature_name,
            "Finite_Count":
                finite_count,
            "NaN_Count":
                nan_count,
            "Positive_Infinity_Count":
                positive_infinity_count,
            "Negative_Infinity_Count":
                negative_infinity_count,
            "Nonfinite_Count":
                (
                    nan_count
                    + positive_infinity_count
                    + negative_infinity_count
                ),
            "Missing_Percent":
                (
                    100.0
                    * nan_count
                    / len(
                        df
                    )
                    if len(
                        df
                    )
                    else 0.0
                ),
        })

    return pd.DataFrame(
        rows
    )


def create_engineered_feature_range_summary(
    df,
    engineered_feature_columns=None,
):
    """
    Descriptive range summary. No clipping or transformation is applied.
    """
    if engineered_feature_columns is None:
        engineered_feature_columns = (
            ENGINEERED_THERMODYNAMIC_FEATURES
        )

    rows = []

    for feature_name in engineered_feature_columns:
        values = pd.to_numeric(
            df[
                feature_name
            ],
            errors="coerce",
        )

        finite = values[
            np.isfinite(
                values.to_numpy(
                    dtype=float
                )
            )
        ].astype(
            float
        )

        rows.append({
            "Feature_Name":
                feature_name,
            "Finite_Count":
                int(
                    len(
                        finite
                    )
                ),
            "Minimum":
                (
                    float(
                        finite.min()
                    )
                    if not finite.empty
                    else np.nan
                ),
            "Q1":
                (
                    float(
                        finite.quantile(
                            0.25
                        )
                    )
                    if not finite.empty
                    else np.nan
                ),
            "Median":
                (
                    float(
                        finite.median()
                    )
                    if not finite.empty
                    else np.nan
                ),
            "Mean":
                (
                    float(
                        finite.mean()
                    )
                    if not finite.empty
                    else np.nan
                ),
            "Q3":
                (
                    float(
                        finite.quantile(
                            0.75
                        )
                    )
                    if not finite.empty
                    else np.nan
                ),
            "Maximum":
                (
                    float(
                        finite.max()
                    )
                    if not finite.empty
                    else np.nan
                ),
        })

    return pd.DataFrame(
        rows
    )


def create_thermodynamic_feature_physical_audit(
    df,
):
    """
    Report physically informative counts.

    T/Tc >= 1 should not occur in the retained modeling base when Tc is available.
    T/NBP >= 1 is NOT automatically an error; liquids can be measured above their
    normal boiling point under elevated pressure or other experimental conditions.
    """
    t_over_tc = pd.to_numeric(
        df[
            "FE_T_over_Tc"
        ],
        errors="coerce",
    )

    one_minus = pd.to_numeric(
        df[
            "FE_One_Minus_T_over_Tc"
        ],
        errors="coerce",
    )

    t_over_nbp = pd.to_numeric(
        df[
            "FE_T_over_NBP"
        ],
        errors="coerce",
    )

    rows = [
        {
            "Audit":
                "Rows with T/Tc >= 1",
            "Count":
                int(
                    (
                        t_over_tc
                        >= 1.0
                    ).sum()
                ),
            "Interpretation":
                "Should be 0 for retained rows with available Tc.",
        },
        {
            "Audit":
                "Rows with 1-T/Tc <= 0",
            "Count":
                int(
                    (
                        one_minus
                        <= 0.0
                    ).sum()
                ),
            "Interpretation":
                "Should be 0 for retained rows with available Tc.",
        },
        {
            "Audit":
                "Rows with T/NBP >= 1",
            "Count":
                int(
                    (
                        t_over_nbp
                        >= 1.0
                    ).sum()
                ),
            "Interpretation":
                "Diagnostic only; not automatically invalid.",
        },
    ]

    return pd.DataFrame(
        rows
    )


def create_feature_engineering_part2_summary(
    df,
    source_audit,
    formula_checks,
    missingness_summary,
    physical_audit,
):
    """
    Compact Part-2 summary.
    """
    tc_missing = int(
        source_audit.loc[
            source_audit[
                "Source_Column"
            ].eq(
                "Final_Tc_K"
            ),
            "Missing_Count",
        ].iloc[0]
    )

    nbp_missing = int(
        source_audit.loc[
            source_audit[
                "Source_Column"
            ].eq(
                "Final_NBP_K"
            ),
            "Missing_Count",
        ].iloc[0]
    )

    t_ge_tc_count = int(
        physical_audit.loc[
            physical_audit[
                "Audit"
            ].eq(
                "Rows with T/Tc >= 1"
            ),
            "Count",
        ].iloc[0]
    )

    return pd.DataFrame([
        {
            "Metric":
                "Measurement rows retained",
            "Value":
                len(
                    df
                ),
        },
        {
            "Metric":
                "Unique compounds retained",
            "Value":
                df[
                    "Compound_ID"
                ].nunique(
                    dropna=True
                ),
        },
        {
            "Metric":
                "Engineered thermodynamic features created",
            "Value":
                len(
                    ENGINEERED_THERMODYNAMIC_FEATURES
                ),
        },
        {
            "Metric":
                "Rows missing Tc",
            "Value":
                tc_missing,
        },
        {
            "Metric":
                "Rows missing NBP",
            "Value":
                nbp_missing,
        },
        {
            "Metric":
                "Rows with T/Tc >= 1",
            "Value":
                t_ge_tc_count,
        },
        {
            "Metric":
                "Formula/integrity checks passed",
            "Value":
                int(
                    formula_checks[
                        "Pass"
                    ].sum()
                ),
        },
        {
            "Metric":
                "Formula/integrity checks total",
            "Value":
                len(
                    formula_checks
                ),
        },
        {
            "Metric":
                "Engineered-feature +/-inf cells",
            "Value":
                int(
                    missingness_summary[
                        "Positive_Infinity_Count"
                    ].sum()
                    + missingness_summary[
                        "Negative_Infinity_Count"
                    ].sum()
                ),
        },
        {
            "Metric":
                "Rows removed in Part 2",
            "Value":
                0,
        },
        {
            "Metric":
                "Imputation performed in Part 2",
            "Value":
                0,
        },
        {
            "Metric":
                "Scaling performed in Part 2",
            "Value":
                0,
        },
        {
            "Metric":
                "Categorical encoding performed in Part 2",
            "Value":
                0,
        },
    ])



FEATURE_SET_METADATA_COLUMNS = [
    "Record Id",
    "Compound_ID",
    "Final_Preferred_Compound_Name",
]

FEATURE_SET_TARGET_COLUMN = "log10_Viscosity"

FEATURE_SET_CLASS_COLUMN = "Final_Assigned_Group"


def define_feature_sets(
    descriptor_columns,
):
    """
    Define the four hierarchical raw feature sets used by the project.

    The lists contain predictor columns only.
    Identifiers and the target are deliberately excluded.

    Chemical class remains categorical in Notebook 04 and will be one-hot encoded
    only after the compound-wise split in Notebook 05.
    """
    descriptor_columns = list(
        descriptor_columns
    )

    feature_set_a = [
        *descriptor_columns,
        "Temperature K",
        "FE_Inv_T_K_inv",
    ]

    feature_set_b = [
        *feature_set_a,
        FEATURE_SET_CLASS_COLUMN,
    ]

    feature_set_c = [
        *feature_set_b,
        "Final_Tc_K",
        "Final_Pc_MPa",
        "Final_NBP_K",
        "FE_T_over_Tc",
        "FE_One_Minus_T_over_Tc",
        "FE_T_over_NBP",
    ]

    feature_set_d = [
        *feature_set_c,
        "Final_DeltaHvap_NBP_kJ_mol",
    ]

    return {
        "A": feature_set_a,
        "B": feature_set_b,
        "C": feature_set_c,
        "D": feature_set_d,
    }


def validate_feature_sets(
    df,
    feature_sets,
    expected_counts=None,
    target_col=FEATURE_SET_TARGET_COLUMN,
    id_col="Compound_ID",
):
    """
    Validate feature-set hierarchy, existence, uniqueness, and leakage boundaries.
    """
    if expected_counts is None:
        expected_counts = {
            "A": 219,
            "B": 220,
            "C": 226,
            "D": 227,
        }

    checks = []

    for set_name in [
        "A",
        "B",
        "C",
        "D",
    ]:
        columns = feature_sets[
            set_name
        ]

        missing_columns = [
            column
            for column in columns
            if column not in df.columns
        ]

        duplicate_count = (
            len(columns)
            - len(
                set(
                    columns
                )
            )
        )

        checks.extend([
            {
                "Check":
                    f"Feature Set {set_name}: all columns exist",
                "Observed":
                    len(
                        missing_columns
                    ),
                "Expected":
                    0,
                "Pass":
                    len(
                        missing_columns
                    )
                    == 0,
            },
            {
                "Check":
                    f"Feature Set {set_name}: predictor count",
                "Observed":
                    len(
                        columns
                    ),
                "Expected":
                    expected_counts[
                        set_name
                    ],
                "Pass":
                    len(
                        columns
                    )
                    == expected_counts[
                        set_name
                    ],
            },
            {
                "Check":
                    f"Feature Set {set_name}: duplicate predictor names",
                "Observed":
                    duplicate_count,
                "Expected":
                    0,
                "Pass":
                    duplicate_count == 0,
            },
            {
                "Check":
                    f"Feature Set {set_name}: target excluded",
                "Observed":
                    target_col in columns,
                "Expected":
                    False,
                "Pass":
                    target_col not in columns,
            },
            {
                "Check":
                    f"Feature Set {set_name}: Compound_ID excluded from predictors",
                "Observed":
                    id_col in columns,
                "Expected":
                    False,
                "Pass":
                    id_col not in columns,
            },
        ])

    hierarchy_checks = [
        (
            "A subset of B",
            set(
                feature_sets[
                    "A"
                ]
            ).issubset(
                set(
                    feature_sets[
                        "B"
                    ]
                )
            ),
        ),
        (
            "B subset of C",
            set(
                feature_sets[
                    "B"
                ]
            ).issubset(
                set(
                    feature_sets[
                        "C"
                    ]
                )
            ),
        ),
        (
            "C subset of D",
            set(
                feature_sets[
                    "C"
                ]
            ).issubset(
                set(
                    feature_sets[
                        "D"
                    ]
                )
            ),
        ),
    ]

    for label, passed in hierarchy_checks:
        checks.append({
            "Check":
                f"Hierarchy: {label}",
            "Observed":
                bool(
                    passed
                ),
            "Expected":
                True,
            "Pass":
                bool(
                    passed
                ),
        })

    checks.extend([
        {
            "Check":
                "Chemical class excluded from Feature Set A",
            "Observed":
                FEATURE_SET_CLASS_COLUMN
                in feature_sets[
                    "A"
                ],
            "Expected":
                False,
            "Pass":
                FEATURE_SET_CLASS_COLUMN
                not in feature_sets[
                    "A"
                ],
        },
        {
            "Check":
                "Chemical class present in Feature Sets B/C/D",
            "Observed":
                all(
                    FEATURE_SET_CLASS_COLUMN
                    in feature_sets[
                        set_name
                    ]
                    for set_name in [
                        "B",
                        "C",
                        "D",
                    ]
                ),
            "Expected":
                True,
            "Pass":
                all(
                    FEATURE_SET_CLASS_COLUMN
                    in feature_sets[
                        set_name
                    ]
                    for set_name in [
                        "B",
                        "C",
                        "D",
                    ]
                ),
        },
    ])

    return pd.DataFrame(
        checks
    )


def _feature_metadata_record(
    feature_name,
    descriptor_columns,
):
    """
    Return metadata for one predictor.
    """
    if feature_name in descriptor_columns:
        return {
            "Feature_Family":
                "RDKit molecular descriptor",
            "Data_Type":
                "numeric",
            "Source":
                "Notebook 03 RDKit descriptor matrix",
            "Formula":
                "RDKit built-in descriptor",
            "Unit":
                "descriptor-specific / dimensionless",
            "Level":
                "compound-static",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Raw descriptor retained; QC/pruning decisions deferred to Notebook 05.",
        }

    mapping = {
        "Temperature K": {
            "Feature_Family":
                "Measurement condition",
            "Data_Type":
                "numeric",
            "Source":
                "Experimental measurement",
            "Formula":
                "T",
            "Unit":
                "K",
            "Level":
                "measurement-varying",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Raw Kelvin temperature.",
        },
        "FE_Inv_T_K_inv": {
            "Feature_Family":
                "Engineered temperature feature",
            "Data_Type":
                "numeric",
            "Source":
                "Temperature K",
            "Formula":
                "1 / T",
            "Unit":
                "K^-1",
            "Level":
                "measurement-varying",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Physics-motivated inverse-temperature representation.",
        },
        FEATURE_SET_CLASS_COLUMN: {
            "Feature_Family":
                "Chemical class",
            "Data_Type":
                "categorical",
            "Source":
                "Corrected compound master / Phase-6",
            "Formula":
                "Assigned class label",
            "Unit":
                "categorical",
            "Level":
                "compound-static",
            "Requires_Encoding":
                True,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Keep as text in Notebook 04; fit OneHotEncoder after split in Notebook 05.",
        },
        "Final_Tc_K": {
            "Feature_Family":
                "Thermophysical property",
            "Data_Type":
                "numeric",
            "Source":
                "Corrected compound master",
            "Formula":
                "Tc",
            "Unit":
                "K",
            "Level":
                "compound-static",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Critical temperature; missing values are not imputed in Notebook 04.",
        },
        "Final_Pc_MPa": {
            "Feature_Family":
                "Thermophysical property",
            "Data_Type":
                "numeric",
            "Source":
                "Corrected compound master",
            "Formula":
                "Pc",
            "Unit":
                "MPa",
            "Level":
                "compound-static",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Critical pressure; missing values are not imputed in Notebook 04.",
        },
        "Final_NBP_K": {
            "Feature_Family":
                "Thermophysical property",
            "Data_Type":
                "numeric",
            "Source":
                "Corrected compound master",
            "Formula":
                "Tb at normal pressure",
            "Unit":
                "K",
            "Level":
                "compound-static",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Normal boiling point; missing values are not imputed in Notebook 04.",
        },
        "FE_T_over_Tc": {
            "Feature_Family":
                "Engineered thermodynamic feature",
            "Data_Type":
                "numeric",
            "Source":
                "Temperature K + Final_Tc_K",
            "Formula":
                "T / Tc",
            "Unit":
                "dimensionless",
            "Level":
                "measurement-varying",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Measurement reduced temperature; distinct from Final_Tr_at_NBP.",
        },
        "FE_One_Minus_T_over_Tc": {
            "Feature_Family":
                "Engineered thermodynamic feature",
            "Data_Type":
                "numeric",
            "Source":
                "Temperature K + Final_Tc_K",
            "Formula":
                "1 - (T / Tc)",
            "Unit":
                "dimensionless",
            "Level":
                "measurement-varying",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Distance from the critical-temperature limit in reduced-temperature space.",
        },
        "FE_T_over_NBP": {
            "Feature_Family":
                "Engineered thermodynamic feature",
            "Data_Type":
                "numeric",
            "Source":
                "Temperature K + Final_NBP_K",
            "Formula":
                "T / NBP",
            "Unit":
                "dimensionless",
            "Level":
                "measurement-varying",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Temperature relative to normal boiling point.",
        },
        "Final_DeltaHvap_NBP_kJ_mol": {
            "Feature_Family":
                "Thermophysical property",
            "Data_Type":
                "numeric",
            "Source":
                "Corrected compound master",
            "Formula":
                "DeltaHvap at NBP",
            "Unit":
                "kJ/mol",
            "Level":
                "compound-static",
            "Requires_Encoding":
                False,
            "Requires_TrainOnly_Preprocessing":
                True,
            "Notes":
                "Heat of vaporization at normal boiling point.",
        },
    }

    if feature_name not in mapping:
        raise KeyError(
            f"No feature metadata rule is defined for {feature_name}."
        )

    return mapping[
        feature_name
    ]


def build_feature_manifest(
    feature_sets,
    descriptor_columns,
):
    """
    Build one combined reproducibility manifest.

    A feature appears once per Feature Set in which it is used so that exact model
    inputs and order are explicit.
    """
    descriptor_columns = set(
        descriptor_columns
    )

    rows = []

    for set_name in [
        "A",
        "B",
        "C",
        "D",
    ]:
        for feature_order, feature_name in enumerate(
            feature_sets[
                set_name
            ],
            start=1,
        ):
            metadata = (
                _feature_metadata_record(
                    feature_name,
                    descriptor_columns,
                )
            )

            rows.append({
                "Feature_Set":
                    set_name,
                "Feature_Order":
                    feature_order,
                "Feature_Name":
                    feature_name,
                **metadata,
            })

    return pd.DataFrame(
        rows
    )


def build_feature_set_tables(
    df,
    feature_sets,
    metadata_columns=None,
    target_col=FEATURE_SET_TARGET_COLUMN,
):
    """
    Create raw measurement-level tables for Feature Sets A-D.

    The output tables include identifiers and the target for downstream splitting,
    but only the columns listed in feature_sets are predictors.

    No encoding, imputation, scaling, or pruning is performed.
    """
    if metadata_columns is None:
        metadata_columns = (
            FEATURE_SET_METADATA_COLUMNS
        )

    available_metadata = [
        column
        for column in metadata_columns
        if column in df.columns
    ]

    tables = {}

    for set_name, predictors in feature_sets.items():
        table_columns = [
            *available_metadata,
            *predictors,
            target_col,
        ]

        tables[
            set_name
        ] = (
            df[
                table_columns
            ]
            .copy()
        )

    return tables


def create_feature_set_missingness_by_feature(
    feature_tables,
    feature_sets,
):
    """
    Feature-wise missingness/nonfinite audit for every Feature Set.

    Numeric +/-inf values are counted as nonfinite.
    Categorical blanks are counted as missing.
    """
    rows = []

    for set_name in [
        "A",
        "B",
        "C",
        "D",
    ]:
        table = feature_tables[
            set_name
        ]

        for feature_name in feature_sets[
            set_name
        ]:
            series = table[
                feature_name
            ]

            if pd.api.types.is_numeric_dtype(
                series
            ):
                numeric = pd.to_numeric(
                    series,
                    errors="coerce",
                )

                array = numeric.to_numpy(
                    dtype=float
                )

                nan_count = int(
                    np.isnan(
                        array
                    ).sum()
                )

                positive_inf = int(
                    np.isposinf(
                        array
                    ).sum()
                )

                negative_inf = int(
                    np.isneginf(
                        array
                    ).sum()
                )

                missing_or_nonfinite = (
                    nan_count
                    + positive_inf
                    + negative_inf
                )

                data_type = "numeric"

            else:
                stripped = (
                    series.astype(
                        "string"
                    )
                    .str.strip()
                )

                missing_mask = (
                    series.isna()
                    | stripped.eq("")
                )

                nan_count = int(
                    missing_mask.sum()
                )

                positive_inf = 0
                negative_inf = 0
                missing_or_nonfinite = (
                    nan_count
                )
                data_type = "categorical"

            rows.append({
                "Feature_Set":
                    set_name,
                "Feature_Name":
                    feature_name,
                "Data_Type":
                    data_type,
                "Missing_NaN_or_Blank_Count":
                    nan_count,
                "Positive_Infinity_Count":
                    positive_inf,
                "Negative_Infinity_Count":
                    negative_inf,
                "Missing_or_Nonfinite_Count":
                    missing_or_nonfinite,
                "Missing_or_Nonfinite_Percent":
                    (
                        100.0
                        * missing_or_nonfinite
                        / len(
                            table
                        )
                        if len(
                            table
                        )
                        else 0.0
                    ),
            })

    return pd.DataFrame(
        rows
    )


def create_feature_set_qc_summary(
    feature_tables,
    feature_sets,
    feature_missingness_by_feature,
):
    """
    One summary row per Feature Set.
    """
    rows = []

    for set_name in [
        "A",
        "B",
        "C",
        "D",
    ]:
        table = feature_tables[
            set_name
        ]

        predictors = feature_sets[
            set_name
        ]

        numeric_features = [
            feature_name
            for feature_name in predictors
            if pd.api.types.is_numeric_dtype(
                table[
                    feature_name
                ]
            )
        ]

        categorical_features = [
            feature_name
            for feature_name in predictors
            if feature_name
            not in numeric_features
        ]

        missingness = (
            feature_missingness_by_feature[
                feature_missingness_by_feature[
                    "Feature_Set"
                ].eq(
                    set_name
                )
            ]
        )

        total_missing_cells = int(
            missingness[
                "Missing_or_Nonfinite_Count"
            ].sum()
        )

        feature_missing_mask = pd.DataFrame(
            index=table.index
        )

        for feature_name in predictors:
            series = table[
                feature_name
            ]

            if pd.api.types.is_numeric_dtype(
                series
            ):
                numeric = pd.to_numeric(
                    series,
                    errors="coerce",
                )

                feature_missing_mask[
                    feature_name
                ] = ~np.isfinite(
                    numeric.to_numpy(
                        dtype=float
                    )
                )

            else:
                stripped = (
                    series.astype(
                        "string"
                    )
                    .str.strip()
                )

                feature_missing_mask[
                    feature_name
                ] = (
                    series.isna()
                    | stripped.eq("")
                )

        rows_with_any_missing = int(
            feature_missing_mask.any(
                axis=1
            ).sum()
        )

        rows.append({
            "Feature_Set":
                set_name,
            "Measurement_Rows":
                len(
                    table
                ),
            "Unique_Compounds":
                table[
                    "Compound_ID"
                ].nunique(
                    dropna=True
                ),
            "Predictor_Count_Raw":
                len(
                    predictors
                ),
            "Numeric_Predictors":
                len(
                    numeric_features
                ),
            "Categorical_Predictors":
                len(
                    categorical_features
                ),
            "Total_Missing_or_Nonfinite_Feature_Cells":
                total_missing_cells,
            "Rows_With_Any_Missing_or_Nonfinite_Feature":
                rows_with_any_missing,
            "Complete_Feature_Rows":
                (
                    len(
                        table
                    )
                    - rows_with_any_missing
                ),
            "Rows_Removed_In_Notebook04_Part3":
                0,
            "Imputation_Performed":
                False,
            "Encoding_Performed":
                False,
            "Scaling_Performed":
                False,
        })

    return pd.DataFrame(
        rows
    )


def validate_feature_set_tables(
    source_df,
    feature_tables,
    feature_sets,
    target_col=FEATURE_SET_TARGET_COLUMN,
    expected_measurement_rows=10202,
    expected_unique_compounds=1276,
):
    """
    Verify raw Feature Set exports preserve rows, grouping IDs, and target values.
    """
    checks = []

    source_target = pd.to_numeric(
        source_df[
            target_col
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    source_ids = (
        source_df[
            "Compound_ID"
        ]
        .astype(str)
        .reset_index(
            drop=True
        )
    )

    for set_name in [
        "A",
        "B",
        "C",
        "D",
    ]:
        table = feature_tables[
            set_name
        ]

        table_target = pd.to_numeric(
            table[
                target_col
            ],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        target_unchanged = (
            len(
                source_target
            )
            == len(
                table_target
            )
            and np.allclose(
                source_target,
                table_target,
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
        )

        id_sequence_unchanged = (
            source_ids.equals(
                table[
                    "Compound_ID"
                ]
                .astype(str)
                .reset_index(
                    drop=True
                )
            )
        )

        checks.extend([
            {
                "Check":
                    f"Feature Set {set_name}: measurement rows",
                "Observed":
                    len(
                        table
                    ),
                "Expected":
                    expected_measurement_rows,
                "Pass":
                    len(
                        table
                    )
                    == expected_measurement_rows,
            },
            {
                "Check":
                    f"Feature Set {set_name}: unique compounds",
                "Observed":
                    table[
                        "Compound_ID"
                    ].nunique(
                        dropna=True
                    ),
                "Expected":
                    expected_unique_compounds,
                "Pass":
                    table[
                        "Compound_ID"
                    ].nunique(
                        dropna=True
                    )
                    == expected_unique_compounds,
            },
            {
                "Check":
                    f"Feature Set {set_name}: predictors present",
                "Observed":
                    sum(
                        column
                        in table.columns
                        for column
                        in feature_sets[
                            set_name
                        ]
                    ),
                "Expected":
                    len(
                        feature_sets[
                            set_name
                        ]
                    ),
                "Pass":
                    all(
                        column
                        in table.columns
                        for column
                        in feature_sets[
                            set_name
                        ]
                    ),
            },
            {
                "Check":
                    f"Feature Set {set_name}: Compound_ID order unchanged",
                "Observed":
                    bool(
                        id_sequence_unchanged
                    ),
                "Expected":
                    True,
                "Pass":
                    bool(
                        id_sequence_unchanged
                    ),
            },
            {
                "Check":
                    f"Feature Set {set_name}: target unchanged",
                "Observed":
                    bool(
                        target_unchanged
                    ),
                "Expected":
                    True,
                "Pass":
                    bool(
                        target_unchanged
                    ),
            },
        ])

    return pd.DataFrame(
        checks
    )


def create_feature_engineering_part3_summary(
    feature_sets,
    feature_set_qc,
):
    """
    Compact Part-3 handoff summary.
    """
    rows = []

    for set_name in [
        "A",
        "B",
        "C",
        "D",
    ]:
        qc_row = (
            feature_set_qc[
                feature_set_qc[
                    "Feature_Set"
                ].eq(
                    set_name
                )
            ]
            .iloc[0]
        )

        rows.append({
            "Feature_Set":
                set_name,
            "Predictor_Count_Raw":
                len(
                    feature_sets[
                        set_name
                    ]
                ),
            "Measurement_Rows":
                int(
                    qc_row[
                        "Measurement_Rows"
                    ]
                ),
            "Unique_Compounds":
                int(
                    qc_row[
                        "Unique_Compounds"
                    ]
                ),
            "Categorical_Predictors":
                int(
                    qc_row[
                        "Categorical_Predictors"
                    ]
                ),
            "Rows_With_Any_Missing_or_Nonfinite_Feature":
                int(
                    qc_row[
                        "Rows_With_Any_Missing_or_Nonfinite_Feature"
                    ]
                ),
            "Rows_Removed":
                0,
            "OneHot_Encoding":
                "NOT YET — Notebook 05 after split",
            "Scaling":
                "NOT YET — Notebook 05 after split",
            "Imputation":
                "NOT YET — Notebook 05 after split",
        })

    return pd.DataFrame(
        rows
    )



def build_feature_engineered_master(part2_checkpoint):
    """
    Freeze the final deterministic feature-engineered measurement table.
    No imputation, encoding, scaling, pruning, or split is performed.
    """
    return (
        part2_checkpoint
        .drop(
            columns=[
                "_FeatureEngineering_Row_Order",
                "_Descriptor_Merge_Status",
            ],
            errors="ignore",
        )
        .copy()
        .reset_index(drop=True)
    )


def create_feature_engineered_master_checks(
    source_df,
    final_master,
    descriptor_columns,
    feature_sets,
    expected_measurement_rows=10202,
    expected_unique_compounds=1276,
    expected_descriptor_count=217,
    target_col="log10_Viscosity",
    id_col="Compound_ID",
):
    """
    Final Notebook-04 integrity and leakage-boundary checks.
    """
    required_engineered = list(ENGINEERED_THERMODYNAMIC_FEATURES)

    required_static = [
        "Final_Assigned_Group",
        "Final_Tc_K",
        "Final_Pc_MPa",
        "Final_NBP_K",
        "Final_DeltaHvap_NBP_kJ_mol",
    ]

    predictor_union = sorted(
        set().union(
            *[
                set(feature_sets[name])
                for name in ["A", "B", "C", "D"]
            ]
        )
    )

    missing_descriptors = [
        c for c in descriptor_columns
        if c not in final_master.columns
    ]

    missing_engineered = [
        c for c in required_engineered
        if c not in final_master.columns
    ]

    missing_static = [
        c for c in required_static
        if c not in final_master.columns
    ]

    missing_predictors = [
        c for c in predictor_union
        if c not in final_master.columns
    ]

    temporary_columns = [
        c
        for c in [
            "_FeatureEngineering_Row_Order",
            "_Descriptor_Merge_Status",
        ]
        if c in final_master.columns
    ]

    one_hot_like_columns = [
        c
        for c in final_master.columns
        if (
            c.startswith("Final_Assigned_Group_")
            or c.startswith("Class_")
        )
    ]

    original_target = pd.to_numeric(
        source_df[target_col],
        errors="coerce",
    ).to_numpy(dtype=float)

    final_target = pd.to_numeric(
        final_master[target_col],
        errors="coerce",
    ).to_numpy(dtype=float)

    target_unchanged = (
        len(original_target) == len(final_target)
        and np.allclose(
            original_target,
            final_target,
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
    )

    id_sequence_unchanged = (
        source_df[id_col]
        .astype(str)
        .reset_index(drop=True)
        .equals(
            final_master[id_col]
            .astype(str)
            .reset_index(drop=True)
        )
    )

    class_count = (
        final_master["Final_Assigned_Group"]
        .dropna()
        .astype(str)
        .str.strip()
        .nunique()
    )

    checks = pd.DataFrame([
        {
            "Check": "Final measurement rows",
            "Observed": len(final_master),
            "Expected": expected_measurement_rows,
            "Pass": len(final_master) == expected_measurement_rows,
        },
        {
            "Check": "Final unique Compound_ID",
            "Observed": final_master[id_col].nunique(dropna=True),
            "Expected": expected_unique_compounds,
            "Pass": (
                final_master[id_col].nunique(dropna=True)
                == expected_unique_compounds
            ),
        },
        {
            "Check": "RDKit descriptors retained",
            "Observed": len(descriptor_columns) - len(missing_descriptors),
            "Expected": expected_descriptor_count,
            "Pass": (
                len(descriptor_columns) == expected_descriptor_count
                and len(missing_descriptors) == 0
            ),
        },
        {
            "Check": "Engineered thermodynamic features retained",
            "Observed": len(required_engineered) - len(missing_engineered),
            "Expected": len(required_engineered),
            "Pass": len(missing_engineered) == 0,
        },
        {
            "Check": "Required chemistry/thermophysical columns retained",
            "Observed": len(required_static) - len(missing_static),
            "Expected": len(required_static),
            "Pass": len(missing_static) == 0,
        },
        {
            "Check": "All A/B/C/D predictors available",
            "Observed": len(predictor_union) - len(missing_predictors),
            "Expected": len(predictor_union),
            "Pass": len(missing_predictors) == 0,
        },
        {
            "Check": "Compound_ID row sequence unchanged",
            "Observed": bool(id_sequence_unchanged),
            "Expected": True,
            "Pass": bool(id_sequence_unchanged),
        },
        {
            "Check": "Target log10_Viscosity unchanged",
            "Observed": bool(target_unchanged),
            "Expected": True,
            "Pass": bool(target_unchanged),
        },
        {
            "Check": "Temporary merge-helper columns removed",
            "Observed": len(temporary_columns),
            "Expected": 0,
            "Pass": len(temporary_columns) == 0,
        },
        {
            "Check": "Chemical class categories retained",
            "Observed": class_count,
            "Expected": 3,
            "Pass": (
                class_count == 3
                and final_master["Final_Assigned_Group"].isna().sum() == 0
            ),
        },
        {
            "Check": "One-hot class columns absent",
            "Observed": len(one_hot_like_columns),
            "Expected": 0,
            "Pass": len(one_hot_like_columns) == 0,
        },
    ])

    return checks


def create_notebook05_handoff_manifest():
    """
    Explicit file-level handoff from Notebook 04 to Notebook 05.
    """
    return pd.DataFrame([
        {
            "Item": "Final feature-engineered master",
            "Path": "data/features/04_feature_engineered_measurements.csv",
            "Role": "Authoritative measurement-level Notebook-04 master",
            "Notebook05_Action": "Use for split/preprocessing orchestration and audits",
        },
        {
            "Item": "Feature Set A raw table",
            "Path": "data/features/04_feature_set_A_raw.csv",
            "Role": "Structure + temperature experiment",
            "Notebook05_Action": "Compound-wise split, then train-only preprocessing",
        },
        {
            "Item": "Feature Set B raw table",
            "Path": "data/features/04_feature_set_B_raw.csv",
            "Role": "A + categorical chemical class",
            "Notebook05_Action": "Fit OneHotEncoder only after split",
        },
        {
            "Item": "Feature Set C raw table",
            "Path": "data/features/04_feature_set_C_raw.csv",
            "Role": "B + critical/boiling thermodynamic information",
            "Notebook05_Action": "Fit imputation/filtering/scaling only on training data",
        },
        {
            "Item": "Feature Set D raw table",
            "Path": "data/features/04_feature_set_D_raw.csv",
            "Role": "C + heat of vaporization",
            "Notebook05_Action": "Fit imputation/filtering/scaling only on training data",
        },
        {
            "Item": "Combined feature manifest",
            "Path": "audit/feature_engineering/04_feature_manifest.csv",
            "Role": "Exact feature names/order/source/formula/type",
            "Notebook05_Action": "Use as reproducibility contract",
        },
    ])


def create_notebook05_preprocessing_contract():
    """
    Leakage-safe order for Notebook 05.
    """
    return pd.DataFrame([
        {
            "Order": 1,
            "Notebook05_Step": "Compound-wise split",
            "Fit_On": "Compound_ID groups",
            "Apply_To": "Create development/train and held-out test partitions",
            "Why": "Prevents the same compound appearing on both sides.",
        },
        {
            "Order": 2,
            "Notebook05_Step": "Missing-value strategy",
            "Fit_On": "Development/training data only",
            "Apply_To": "Validation/test with frozen fitted values",
            "Why": "Prevents test-distribution leakage.",
        },
        {
            "Order": 3,
            "Notebook05_Step": "One-hot encode Final_Assigned_Group",
            "Fit_On": "Development/training data only",
            "Apply_To": "Validation/test with handle_unknown='ignore'",
            "Why": "Keeps categorical preprocessing inside the fitted pipeline.",
        },
        {
            "Order": 4,
            "Notebook05_Step": "Constant / near-zero-variance filtering",
            "Fit_On": "Development/training data only",
            "Apply_To": "Validation/test using frozen selected columns",
            "Why": "Avoids held-out-data feature selection.",
        },
        {
            "Order": 5,
            "Notebook05_Step": "Correlation pruning if used",
            "Fit_On": "Development/training data only",
            "Apply_To": "Validation/test using frozen selected columns",
            "Why": "Avoids full-dataset feature-selection leakage.",
        },
        {
            "Order": 6,
            "Notebook05_Step": "Feature scaling where required",
            "Fit_On": "Development/training data only",
            "Apply_To": "Validation/test using frozen scaler parameters",
            "Why": "Prevents held-out mean/variance leakage.",
        },
    ])


def create_feature_engineering_final_summary(
    final_master,
    descriptor_columns,
    feature_sets,
):
    """
    Final Notebook-04 status summary.
    """
    return pd.DataFrame([
        {"Metric": "Final measurement rows", "Value": len(final_master)},
        {
            "Metric": "Final unique compounds",
            "Value": final_master["Compound_ID"].nunique(dropna=True),
        },
        {
            "Metric": "RDKit descriptor columns retained",
            "Value": len(descriptor_columns),
        },
        {
            "Metric": "Deterministic thermodynamic features created",
            "Value": len(ENGINEERED_THERMODYNAMIC_FEATURES),
        },
        {
            "Metric": "Feature Set A raw predictors",
            "Value": len(feature_sets["A"]),
        },
        {
            "Metric": "Feature Set B raw predictors",
            "Value": len(feature_sets["B"]),
        },
        {
            "Metric": "Feature Set C raw predictors",
            "Value": len(feature_sets["C"]),
        },
        {
            "Metric": "Feature Set D raw predictors",
            "Value": len(feature_sets["D"]),
        },
        {
            "Metric": "Chemical-class encoding performed in Notebook 04",
            "Value": "NO",
        },
        {
            "Metric": "Imputation performed in Notebook 04",
            "Value": "NO",
        },
        {
            "Metric": "Scaling performed in Notebook 04",
            "Value": "NO",
        },
        {
            "Metric": "Feature pruning performed in Notebook 04",
            "Value": "NO",
        },
        {
            "Metric": "Train/test split performed in Notebook 04",
            "Value": "NO",
        },
        {
            "Metric": "Rows removed in Notebook 04",
            "Value": 0,
        },
    ])
