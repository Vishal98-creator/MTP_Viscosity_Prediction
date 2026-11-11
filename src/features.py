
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
