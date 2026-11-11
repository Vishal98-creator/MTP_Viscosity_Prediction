
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_IDENTITY_COLUMNS = [
    "Compound_ID",
    "Final_Preferred_Compound_Name",
    "Final_CAS",
    "Final_SMILES",
    "Final_Assigned_Group",
]


def extract_unique_compounds(
    df,
    expected_unique_compounds=None,
):
    """
    Build a one-row-per-compound table from the final Phase-6 modeling base.

    Identity fields must be internally consistent within each Compound_ID.
    """
    missing = [
        column
        for column in REQUIRED_IDENTITY_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    audit_rows = []

    for column in REQUIRED_IDENTITY_COLUMNS[1:]:
        counts = (
            df.groupby(
                "Compound_ID",
                dropna=False,
            )[column]
            .nunique(
                dropna=False
            )
        )

        for compound_id, unique_count in counts[
            counts > 1
        ].items():
            audit_rows.append({
                "Compound_ID": compound_id,
                "Column": column,
                "Unique_Value_Count": int(unique_count),
            })

    audit = pd.DataFrame(
        audit_rows,
        columns=[
            "Compound_ID",
            "Column",
            "Unique_Value_Count",
        ],
    )

    if not audit.empty:
        raise ValueError(
            "Compound-level identity inconsistency detected. "
            "Inspect the consistency audit before continuing."
        )

    unique = (
        df[
            REQUIRED_IDENTITY_COLUMNS
        ]
        .drop_duplicates(
            subset=["Compound_ID"]
        )
        .sort_values(
            "Compound_ID"
        )
        .reset_index(
            drop=True
        )
    )

    if (
        expected_unique_compounds is not None
        and len(unique) != expected_unique_compounds
    ):
        raise ValueError(
            f"Expected {expected_unique_compounds} compounds, "
            f"found {len(unique)}."
        )

    if unique["Compound_ID"].duplicated().any():
        raise ValueError(
            "Duplicate Compound_ID values remain after unique-compound extraction."
        )

    return unique, audit


def validate_smiles_with_rdkit(
    unique_compounds,
):
    """
    Parse each Final_SMILES with RDKit.

    Two canonical forms are stored:
    - isomeric canonical SMILES: preserves encoded stereochemistry
    - connectivity-only canonical SMILES: removes stereochemistry for audit only

    The curated Final_SMILES is never overwritten.
    """
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError(
            "RDKit is not installed in the active Python environment."
        ) from exc

    records = []

    for _, row in unique_compounds.iterrows():
        smiles = row["Final_SMILES"]

        status = "VALID"
        canonical_isomeric = None
        canonical_connectivity = None
        error = None

        if pd.isna(smiles) or not str(smiles).strip():
            status = "MISSING"
            error = "Final_SMILES is missing or blank."

        else:
            try:
                mol = Chem.MolFromSmiles(
                    str(smiles).strip()
                )

                if mol is None:
                    status = "INVALID"
                    error = (
                        "RDKit MolFromSmiles returned None."
                    )

                else:
                    canonical_isomeric = (
                        Chem.MolToSmiles(
                            mol,
                            canonical=True,
                            isomericSmiles=True,
                        )
                    )

                    canonical_connectivity = (
                        Chem.MolToSmiles(
                            mol,
                            canonical=True,
                            isomericSmiles=False,
                        )
                    )

            except Exception as exc:
                status = "INVALID"
                error = str(exc)

        records.append({
            "Compound_ID":
                row["Compound_ID"],
            "Final_Preferred_Compound_Name":
                row["Final_Preferred_Compound_Name"],
            "Final_CAS":
                row["Final_CAS"],
            "Final_SMILES":
                row["Final_SMILES"],
            "Final_Assigned_Group":
                row["Final_Assigned_Group"],
            "SMILES_Validation_Status":
                status,
            "RDKit_Canonical_Isomeric_SMILES":
                canonical_isomeric,
            "RDKit_Canonical_Connectivity_SMILES":
                canonical_connectivity,
            "SMILES_Validation_Error":
                error,
        })

    return pd.DataFrame(
        records
    )


def create_duplicate_canonical_structure_audit(
    smiles_validation,
    canonical_col="RDKit_Canonical_Isomeric_SMILES",
):
    """
    Find different Compound_ID values resolving to the same exact isomeric
    molecular structure.

    This is an audit only. No compounds are merged or removed here.
    """
    valid = smiles_validation[
        smiles_validation[
            "SMILES_Validation_Status"
        ].eq(
            "VALID"
        )
    ].copy()

    duplicate_mask = valid[
        canonical_col
    ].duplicated(
        keep=False
    )

    duplicates = valid[
        duplicate_mask
    ].copy()

    if duplicates.empty:
        return pd.DataFrame(
            columns=list(
                valid.columns
            )
            + [
                "Canonical_Structure_Group_Size"
            ]
        )

    duplicates[
        "Canonical_Structure_Group_Size"
    ] = (
        duplicates.groupby(
            canonical_col
        )[
            "Compound_ID"
        ]
        .transform(
            "size"
        )
    )

    return (
        duplicates.sort_values(
            [
                canonical_col,
                "Compound_ID",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def create_smiles_validation_summary(
    smiles_validation,
    rdkit_version,
):
    counts = (
        smiles_validation[
            "SMILES_Validation_Status"
        ]
        .value_counts(
            dropna=False
        )
        .to_dict()
    )

    total = len(
        smiles_validation
    )

    valid = int(
        counts.get(
            "VALID",
            0
        )
    )

    invalid = int(
        counts.get(
            "INVALID",
            0
        )
    )

    missing = int(
        counts.get(
            "MISSING",
            0
        )
    )

    return pd.DataFrame([
        {
            "Metric":
                "Unique compounds",
            "Value":
                total,
        },
        {
            "Metric":
                "Valid SMILES",
            "Value":
                valid,
        },
        {
            "Metric":
                "Invalid SMILES",
            "Value":
                invalid,
        },
        {
            "Metric":
                "Missing SMILES",
            "Value":
                missing,
        },
        {
            "Metric":
                "Valid SMILES percent",
            "Value":
                (
                    100.0 * valid / total
                    if total
                    else 0.0
                ),
        },
        {
            "Metric":
                "RDKit version",
            "Value":
                rdkit_version,
        },
    ])


def get_rdkit_2d_descriptor_registry():
    """
    Return the RDKit built-in descriptor registry available in the active version.

    The exact descriptor count is intentionally discovered at runtime because RDKit
    may add or change descriptors between releases.
    """
    try:
        from rdkit.Chem import Descriptors
    except ImportError as exc:
        raise ImportError(
            "RDKit is not installed in the active Python environment."
        ) from exc

    descriptor_list = getattr(
        Descriptors,
        "descList",
        Descriptors._descList,
    )

    names = [
        name
        for name, _ in descriptor_list
    ]

    if len(names) != len(set(names)):
        raise ValueError(
            "Duplicate descriptor names were found in the RDKit descriptor registry."
        )

    registry = pd.DataFrame({
        "Descriptor_Index":
            range(
                1,
                len(names) + 1
            ),
        "Descriptor_Name":
            names,
        "Descriptor_Family":
            "RDKit built-in molecular descriptor",
    })

    return (
        descriptor_list,
        registry
    )


def calculate_rdkit_2d_descriptors(
    unique_compounds,
    smiles_validation,
):
    """
    Calculate the complete RDKit descriptor registry once per retained compound.

    Returns
    -------
    descriptor_table : identity columns + RDKit canonical SMILES + descriptors
    failure_audit    : explicit descriptor calculation exceptions / None returns
    registry         : descriptor names used in this RDKit version

    Important
    ---------
    NaN / +/-inf values produced numerically are not silently altered here.
    They are captured separately by create_descriptor_nonfinite_audit().
    """
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError(
            "RDKit is not installed in the active Python environment."
        ) from exc

    descriptor_list, registry = (
        get_rdkit_2d_descriptor_registry()
    )

    validation = (
        smiles_validation[
            [
                "Compound_ID",
                "SMILES_Validation_Status",
                "RDKit_Canonical_Isomeric_SMILES",
            ]
        ]
        .copy()
    )

    work = unique_compounds.merge(
        validation,
        on="Compound_ID",
        how="left",
        validate="one_to_one",
    )

    invalid = work[
        ~work[
            "SMILES_Validation_Status"
        ].eq(
            "VALID"
        )
    ]

    if not invalid.empty:
        raise ValueError(
            "Full descriptor calculation requires all retained compounds "
            "to have VALID SMILES."
        )

    descriptor_rows = []
    failures = []

    for _, row in work.iterrows():
        compound_id = row[
            "Compound_ID"
        ]

        canonical_smiles = row[
            "RDKit_Canonical_Isomeric_SMILES"
        ]

        mol = Chem.MolFromSmiles(
            canonical_smiles
        )

        if mol is None:
            raise ValueError(
                f"RDKit unexpectedly failed to reparse canonical SMILES "
                f"for {compound_id}."
            )

        values = {}

        for descriptor_name, descriptor_function in descriptor_list:
            try:
                value = descriptor_function(
                    mol
                )

                if value is None:
                    values[
                        descriptor_name
                    ] = np.nan

                    failures.append({
                        "Compound_ID":
                            compound_id,
                        "Descriptor_Name":
                            descriptor_name,
                        "Failure_Type":
                            "RETURNED_NONE",
                        "Failure_Message":
                            "Descriptor function returned None.",
                    })

                else:
                    values[
                        descriptor_name
                    ] = float(
                        value
                    )

            except Exception as exc:
                values[
                    descriptor_name
                ] = np.nan

                failures.append({
                    "Compound_ID":
                        compound_id,
                    "Descriptor_Name":
                        descriptor_name,
                    "Failure_Type":
                        "EXCEPTION",
                    "Failure_Message":
                        str(exc),
                })

        descriptor_rows.append(
            values
        )

    descriptor_numeric = pd.DataFrame(
        descriptor_rows
    )

    expected_names = registry[
        "Descriptor_Name"
    ].tolist()

    descriptor_numeric = descriptor_numeric[
        expected_names
    ]

    identity_columns = (
        work[
            [
                "Compound_ID",
                "Final_Preferred_Compound_Name",
                "Final_CAS",
                "Final_SMILES",
                "RDKit_Canonical_Isomeric_SMILES",
                "Final_Assigned_Group",
            ]
        ]
        .reset_index(
            drop=True
        )
    )

    descriptor_table = pd.concat(
        [
            identity_columns,
            descriptor_numeric.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    failure_audit = pd.DataFrame(
        failures,
        columns=[
            "Compound_ID",
            "Descriptor_Name",
            "Failure_Type",
            "Failure_Message",
        ],
    )

    return (
        descriptor_table,
        failure_audit,
        registry,
    )


def get_descriptor_columns(
    descriptor_table,
    registry,
):
    """
    Return numeric descriptor columns in registry order.
    """
    descriptor_names = registry[
        "Descriptor_Name"
    ].tolist()

    missing = [
        name
        for name in descriptor_names
        if name not in descriptor_table.columns
    ]

    if missing:
        raise KeyError(
            "Descriptor table is missing RDKit descriptor columns: "
            + ", ".join(missing)
        )

    return descriptor_names


def create_descriptor_nonfinite_audit(
    descriptor_table,
    registry,
):
    """
    Record NaN and +/-inf descriptor values without modifying them.

    Final treatment belongs to the descriptor-QC / preprocessing stage.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    rows = []

    for descriptor_name in descriptor_columns:
        values = pd.to_numeric(
            descriptor_table[
                descriptor_name
            ],
            errors="coerce",
        )

        nan_mask = values.isna()
        posinf_mask = np.isposinf(
            values.to_numpy(
                dtype=float
            )
        )
        neginf_mask = np.isneginf(
            values.to_numpy(
                dtype=float
            )
        )

        for idx in descriptor_table.index[
            nan_mask
        ]:
            rows.append({
                "Compound_ID":
                    descriptor_table.at[
                        idx,
                        "Compound_ID",
                    ],
                "Final_Preferred_Compound_Name":
                    descriptor_table.at[
                        idx,
                        "Final_Preferred_Compound_Name",
                    ],
                "Descriptor_Name":
                    descriptor_name,
                "Nonfinite_Type":
                    "NaN",
            })

        for idx in descriptor_table.index[
            posinf_mask
        ]:
            rows.append({
                "Compound_ID":
                    descriptor_table.at[
                        idx,
                        "Compound_ID",
                    ],
                "Final_Preferred_Compound_Name":
                    descriptor_table.at[
                        idx,
                        "Final_Preferred_Compound_Name",
                    ],
                "Descriptor_Name":
                    descriptor_name,
                "Nonfinite_Type":
                    "+inf",
            })

        for idx in descriptor_table.index[
            neginf_mask
        ]:
            rows.append({
                "Compound_ID":
                    descriptor_table.at[
                        idx,
                        "Compound_ID",
                    ],
                "Final_Preferred_Compound_Name":
                    descriptor_table.at[
                        idx,
                        "Final_Preferred_Compound_Name",
                    ],
                "Descriptor_Name":
                    descriptor_name,
                "Nonfinite_Type":
                    "-inf",
            })

    return pd.DataFrame(
        rows,
        columns=[
            "Compound_ID",
            "Final_Preferred_Compound_Name",
            "Descriptor_Name",
            "Nonfinite_Type",
        ],
    )


def validate_raw_descriptor_matrix(
    descriptor_table,
    registry,
    expected_unique_compounds=None,
):
    """
    Basic generation-level validation.

    This does NOT perform feature pruning, imputation, scaling, or correlation-based
    descriptor removal.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    rows = []

    row_count = len(
        descriptor_table
    )

    unique_ids = descriptor_table[
        "Compound_ID"
    ].nunique(
        dropna=True
    )

    rows.append({
        "Check":
            "Descriptor table row count",
        "Observed":
            row_count,
        "Expected":
            (
                expected_unique_compounds
                if expected_unique_compounds is not None
                else row_count
            ),
        "Pass":
            (
                True
                if expected_unique_compounds is None
                else row_count == expected_unique_compounds
            ),
    })

    rows.append({
        "Check":
            "Unique Compound_ID count",
        "Observed":
            unique_ids,
        "Expected":
            row_count,
        "Pass":
            unique_ids == row_count,
    })

    rows.append({
        "Check":
            "RDKit descriptor column count",
        "Observed":
            len(descriptor_columns),
        "Expected":
            len(registry),
        "Pass":
            len(descriptor_columns) == len(registry),
    })

    duplicate_ids = int(
        descriptor_table[
            "Compound_ID"
        ]
        .duplicated()
        .sum()
    )

    rows.append({
        "Check":
            "Duplicate Compound_ID rows",
        "Observed":
            duplicate_ids,
        "Expected":
            0,
        "Pass":
            duplicate_ids == 0,
    })

    non_numeric_columns = [
        column
        for column in descriptor_columns
        if not pd.api.types.is_numeric_dtype(
            descriptor_table[
                column
            ]
        )
    ]

    rows.append({
        "Check":
            "Non-numeric descriptor columns",
        "Observed":
            len(non_numeric_columns),
        "Expected":
            0,
        "Pass":
            len(non_numeric_columns) == 0,
    })

    return pd.DataFrame(
        rows
    )


def create_descriptor_part2_summary(
    descriptor_table,
    registry,
    failure_audit,
    nonfinite_audit,
    rdkit_version,
):
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    nan_cells = int(
        descriptor_table[
            descriptor_columns
        ]
        .isna()
        .sum()
        .sum()
    )

    posinf_cells = int(
        np.isposinf(
            descriptor_table[
                descriptor_columns
            ]
            .to_numpy(
                dtype=float
            )
        ).sum()
    )

    neginf_cells = int(
        np.isneginf(
            descriptor_table[
                descriptor_columns
            ]
            .to_numpy(
                dtype=float
            )
        ).sum()
    )

    compounds_with_nonfinite = int(
        nonfinite_audit[
            "Compound_ID"
        ].nunique()
        if not nonfinite_audit.empty
        else 0
    )

    descriptors_with_nonfinite = int(
        nonfinite_audit[
            "Descriptor_Name"
        ].nunique()
        if not nonfinite_audit.empty
        else 0
    )

    return pd.DataFrame([
        {
            "Metric":
                "Unique compounds processed",
            "Value":
                len(descriptor_table),
        },
        {
            "Metric":
                "RDKit descriptor count",
            "Value":
                len(registry),
        },
        {
            "Metric":
                "Descriptor calculation exceptions / None returns",
            "Value":
                len(failure_audit),
        },
        {
            "Metric":
                "NaN descriptor cells",
            "Value":
                nan_cells,
        },
        {
            "Metric":
                "+inf descriptor cells",
            "Value":
                posinf_cells,
        },
        {
            "Metric":
                "-inf descriptor cells",
            "Value":
                neginf_cells,
        },
        {
            "Metric":
                "Compounds with >=1 nonfinite descriptor",
            "Value":
                compounds_with_nonfinite,
        },
        {
            "Metric":
                "Descriptors with >=1 nonfinite value",
            "Value":
                descriptors_with_nonfinite,
        },
        {
            "Metric":
                "RDKit version",
            "Value":
                rdkit_version,
        },
    ])



CORE_DESCRIPTOR_SPECS = {
    "MolWt": {
        "Label": "Molecular Weight",
        "X_Label": "Molecular weight (g/mol)",
    },
    "MolLogP": {
        "Label": "MolLogP",
        "X_Label": "RDKit MolLogP",
    },
    "TPSA": {
        "Label": "Topological Polar Surface Area",
        "X_Label": "TPSA (Å²)",
    },
    "NumHDonors": {
        "Label": "Hydrogen-Bond Donors",
        "X_Label": "Number of H-bond donors",
    },
    "NumHAcceptors": {
        "Label": "Hydrogen-Bond Acceptors",
        "X_Label": "Number of H-bond acceptors",
    },
    "NumRotatableBonds": {
        "Label": "Rotatable Bonds",
        "X_Label": "Number of rotatable bonds",
    },
    "RingCount": {
        "Label": "Ring Count",
        "X_Label": "Number of rings",
    },
    "FractionCSP3": {
        "Label": "Fraction Csp3",
        "X_Label": "Fraction of carbon atoms that are sp3",
    },
}


def create_descriptor_missingness_summary(
    descriptor_table,
    registry,
):
    """
    Summarize NaN / +/-inf coverage descriptor-by-descriptor.

    No values are changed.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    rows = []

    for descriptor_name in descriptor_columns:
        values = pd.to_numeric(
            descriptor_table[descriptor_name],
            errors="coerce",
        )

        arr = values.to_numpy(
            dtype=float
        )

        nan_count = int(
            np.isnan(arr).sum()
        )

        posinf_count = int(
            np.isposinf(arr).sum()
        )

        neginf_count = int(
            np.isneginf(arr).sum()
        )

        finite_count = int(
            np.isfinite(arr).sum()
        )

        nonfinite_count = (
            nan_count
            + posinf_count
            + neginf_count
        )

        rows.append({
            "Descriptor_Name":
                descriptor_name,
            "Finite_Count":
                finite_count,
            "NaN_Count":
                nan_count,
            "Positive_Infinity_Count":
                posinf_count,
            "Negative_Infinity_Count":
                neginf_count,
            "Nonfinite_Count":
                nonfinite_count,
            "Nonfinite_Percent":
                (
                    100.0
                    * nonfinite_count
                    / len(values)
                    if len(values)
                    else 0.0
                ),
        })

    return (
        pd.DataFrame(rows)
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


def create_constant_descriptor_audit(
    descriptor_table,
    registry,
):
    """
    Detect descriptors with exactly one unique finite value.

    This is an audit only. No descriptor is removed in Notebook 03.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    rows = []

    for descriptor_name in descriptor_columns:
        values = pd.to_numeric(
            descriptor_table[
                descriptor_name
            ],
            errors="coerce",
        )

        finite = values[
            np.isfinite(
                values.to_numpy(
                    dtype=float
                )
            )
        ]

        unique_count = int(
            finite.nunique(
                dropna=True
            )
        )

        if unique_count <= 1:
            constant_value = (
                float(finite.iloc[0])
                if not finite.empty
                else np.nan
            )

            rows.append({
                "Descriptor_Name":
                    descriptor_name,
                "Finite_Count":
                    int(len(finite)),
                "Unique_Finite_Values":
                    unique_count,
                "Constant_Value":
                    constant_value,
                "Nonfinite_Count":
                    int(
                        len(values)
                        - len(finite)
                    ),
            })

    return pd.DataFrame(
        rows,
        columns=[
            "Descriptor_Name",
            "Finite_Count",
            "Unique_Finite_Values",
            "Constant_Value",
            "Nonfinite_Count",
        ],
    )


def create_near_zero_variance_audit(
    descriptor_table,
    registry,
    dominant_fraction_threshold=0.99,
):
    """
    Flag prevalence-dominated descriptors.

    Definition used only for descriptive QC:
    - more than one unique finite value; and
    - the most common finite value occurs in at least the chosen fraction
      of finite compounds.

    This scale-independent prevalence screen is more interpretable for mixed RDKit
    descriptor families than applying one raw variance threshold across descriptors
    with very different units.

    No descriptor is removed here.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    rows = []

    for descriptor_name in descriptor_columns:
        values = pd.to_numeric(
            descriptor_table[
                descriptor_name
            ],
            errors="coerce",
        )

        finite = values[
            np.isfinite(
                values.to_numpy(
                    dtype=float
                )
            )
        ]

        if finite.empty:
            continue

        counts = finite.value_counts(
            dropna=False
        )

        unique_count = int(
            finite.nunique(
                dropna=True
            )
        )

        if unique_count <= 1:
            continue

        dominant_count = int(
            counts.iloc[0]
        )

        dominant_fraction = (
            dominant_count
            / len(finite)
        )

        if (
            dominant_fraction
            >= dominant_fraction_threshold
        ):
            rows.append({
                "Descriptor_Name":
                    descriptor_name,
                "Finite_Count":
                    int(len(finite)),
                "Unique_Finite_Values":
                    unique_count,
                "Dominant_Value":
                    float(counts.index[0]),
                "Dominant_Count":
                    dominant_count,
                "Dominant_Fraction":
                    float(dominant_fraction),
                "Dominant_Percent":
                    float(
                        100.0
                        * dominant_fraction
                    ),
                "Percent_Unique":
                    float(
                        100.0
                        * unique_count
                        / len(finite)
                    ),
                "Audit_Threshold":
                    float(
                        dominant_fraction_threshold
                    ),
            })

    if not rows:
        return pd.DataFrame(
            columns=[
                "Descriptor_Name",
                "Finite_Count",
                "Unique_Finite_Values",
                "Dominant_Value",
                "Dominant_Count",
                "Dominant_Fraction",
                "Dominant_Percent",
                "Percent_Unique",
                "Audit_Threshold",
            ]
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            [
                "Dominant_Fraction",
                "Percent_Unique",
                "Descriptor_Name",
            ],
            ascending=[
                False,
                True,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )


def create_descriptor_range_summary(
    descriptor_table,
    registry,
):
    """
    Descriptive finite-value summary for every RDKit descriptor.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    rows = []

    for descriptor_name in descriptor_columns:
        values = pd.to_numeric(
            descriptor_table[
                descriptor_name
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

        if finite.empty:
            rows.append({
                "Descriptor_Name":
                    descriptor_name,
                "Finite_Count":
                    0,
                "Unique_Finite_Values":
                    0,
                "Minimum":
                    np.nan,
                "Q1":
                    np.nan,
                "Median":
                    np.nan,
                "Mean":
                    np.nan,
                "Q3":
                    np.nan,
                "Maximum":
                    np.nan,
                "Std_Dev":
                    np.nan,
                "Skewness":
                    np.nan,
            })
            continue

        rows.append({
            "Descriptor_Name":
                descriptor_name,
            "Finite_Count":
                int(len(finite)),
            "Unique_Finite_Values":
                int(
                    finite.nunique(
                        dropna=True
                    )
                ),
            "Minimum":
                float(
                    finite.min()
                ),
            "Q1":
                float(
                    finite.quantile(
                        0.25
                    )
                ),
            "Median":
                float(
                    finite.median()
                ),
            "Mean":
                float(
                    finite.mean()
                ),
            "Q3":
                float(
                    finite.quantile(
                        0.75
                    )
                ),
            "Maximum":
                float(
                    finite.max()
                ),
            "Std_Dev":
                float(
                    finite.std()
                ),
            "Skewness":
                float(
                    finite.skew()
                ),
        })

    return pd.DataFrame(
        rows
    )


def create_core_descriptor_summary(
    descriptor_table,
    descriptor_specs=None,
):
    """
    Report-friendly summary for a small chemically interpretable descriptor set.
    """
    if descriptor_specs is None:
        descriptor_specs = CORE_DESCRIPTOR_SPECS

    rows = []

    for descriptor_name, spec in descriptor_specs.items():
        if descriptor_name not in descriptor_table.columns:
            continue

        values = pd.to_numeric(
            descriptor_table[
                descriptor_name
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
            "Descriptor_Name":
                descriptor_name,
            "Descriptor_Label":
                spec["Label"],
            "Finite_Count":
                int(len(finite)),
            "Minimum":
                float(
                    finite.min()
                ),
            "Median":
                float(
                    finite.median()
                ),
            "Mean":
                float(
                    finite.mean()
                ),
            "Maximum":
                float(
                    finite.max()
                ),
            "Std_Dev":
                float(
                    finite.std()
                ),
        })

    return pd.DataFrame(
        rows
    )


def save_descriptor_distribution_plot(
    descriptor_table,
    descriptor_name,
    descriptor_label,
    x_label,
    output_path,
):
    """
    Save one descriptor histogram.

    Only finite values are plotted. No rows are removed from the descriptor table.
    """
    import matplotlib.pyplot as plt

    values = pd.to_numeric(
        descriptor_table[
            descriptor_name
        ],
        errors="coerce",
    )

    values = values[
        np.isfinite(
            values.to_numpy(
                dtype=float
            )
        )
    ].astype(
        float
    )

    if values.empty:
        return (
            None,
            None,
        )

    fig, ax = plt.subplots(
        figsize=(
            8,
            5,
        )
    )

    ax.hist(
        values,
        bins="auto",
    )

    median_value = float(
        values.median()
    )

    ax.axvline(
        median_value,
        linestyle="--",
        linewidth=1.5,
        label=(
            f"Median = "
            f"{median_value:.4g}"
        ),
    )

    ax.set_title(
        f"Distribution of {descriptor_label}"
    )

    ax.set_xlabel(
        x_label
    )

    ax.set_ylabel(
        "Number of unique compounds"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    return (
        fig,
        ax,
    )


def save_core_descriptor_distribution_plots(
    descriptor_table,
    output_dir,
    descriptor_specs=None,
):
    """
    Save one separate distribution figure for each core descriptor.
    """
    import matplotlib.pyplot as plt

    if descriptor_specs is None:
        descriptor_specs = CORE_DESCRIPTOR_SPECS

    output_dir = Path(
        output_dir
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_paths = []

    for index, (
        descriptor_name,
        spec,
    ) in enumerate(
        descriptor_specs.items(),
        start=1,
    ):
        if descriptor_name not in descriptor_table.columns:
            continue

        output_path = (
            output_dir
            / (
                f"{index:02d}_"
                f"{descriptor_name}_distribution.png"
            )
        )

        fig, _ = (
            save_descriptor_distribution_plot(
                descriptor_table=
                    descriptor_table,
                descriptor_name=
                    descriptor_name,
                descriptor_label=
                    spec["Label"],
                x_label=
                    spec["X_Label"],
                output_path=
                    output_path,
            )
        )

        if fig is not None:
            plt.close(
                fig
            )
            output_paths.append(
                output_path
            )

    return output_paths


def save_classwise_descriptor_boxplot(
    descriptor_table,
    descriptor_name,
    descriptor_label,
    output_path,
    class_col="Final_Assigned_Group",
):
    """
    Save one class-wise boxplot for a selected descriptor.

    This is descriptive chemistry-space QC only.
    """
    import matplotlib.pyplot as plt

    class_order = (
        descriptor_table[
            class_col
        ]
        .dropna()
        .value_counts()
        .index
        .tolist()
    )

    data = []

    labels = []

    for class_name in class_order:
        values = pd.to_numeric(
            descriptor_table.loc[
                descriptor_table[
                    class_col
                ].eq(
                    class_name
                ),
                descriptor_name,
            ],
            errors="coerce",
        )

        values = values[
            np.isfinite(
                values.to_numpy(
                    dtype=float
                )
            )
        ].astype(
            float
        )

        if values.empty:
            continue

        data.append(
            values.to_numpy()
        )
        labels.append(
            str(class_name)
        )

    if not data:
        return (
            None,
            None,
        )

    fig, ax = plt.subplots(
        figsize=(
            9,
            5.5,
        )
    )

    ax.boxplot(
        data,
        tick_labels=
            labels,
        showfliers=
            False,
    )

    ax.set_title(
        f"Class-wise {descriptor_label}"
    )

    ax.set_xlabel(
        "Chemical class"
    )

    ax.set_ylabel(
        descriptor_label
    )

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    return (
        fig,
        ax,
    )


def create_high_correlation_pair_audit(
    descriptor_table,
    registry,
    constant_descriptors=None,
    method="spearman",
    absolute_threshold=0.95,
    min_pairwise_compounds=100,
):
    """
    Identify highly correlated descriptor pairs for audit only.

    Constant descriptors are excluded because correlation is undefined.

    The output is NOT a feature-removal list. Any final pruning decision must be
    repeated later using development/training data only.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    if constant_descriptors is not None:
        constant_set = set(
            constant_descriptors[
                "Descriptor_Name"
            ].tolist()
        )

        descriptor_columns = [
            column
            for column in descriptor_columns
            if column not in constant_set
        ]

    numeric = (
        descriptor_table[
            descriptor_columns
        ]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .replace(
            [
                np.inf,
                -np.inf,
            ],
            np.nan,
        )
    )

    correlation = numeric.corr(
        method=method,
        min_periods=
            min_pairwise_compounds,
    )

    rows = []

    columns = correlation.columns.tolist()

    for i in range(
        len(columns)
    ):
        for j in range(
            i + 1,
            len(columns),
        ):
            descriptor_a = columns[
                i
            ]

            descriptor_b = columns[
                j
            ]

            coefficient = correlation.iloc[
                i,
                j,
            ]

            if pd.isna(
                coefficient
            ):
                continue

            if (
                abs(
                    float(
                        coefficient
                    )
                )
                < absolute_threshold
            ):
                continue

            overlap = int(
                numeric[
                    [
                        descriptor_a,
                        descriptor_b,
                    ]
                ]
                .dropna()
                .shape[0]
            )

            rows.append({
                "Descriptor_A":
                    descriptor_a,
                "Descriptor_B":
                    descriptor_b,
                "Method":
                    method,
                "Correlation":
                    float(
                        coefficient
                    ),
                "Absolute_Correlation":
                    float(
                        abs(
                            coefficient
                        )
                    ),
                "Pairwise_Compound_Count":
                    overlap,
                "Audit_Threshold":
                    float(
                        absolute_threshold
                    ),
            })

    if not rows:
        return pd.DataFrame(
            columns=[
                "Descriptor_A",
                "Descriptor_B",
                "Method",
                "Correlation",
                "Absolute_Correlation",
                "Pairwise_Compound_Count",
                "Audit_Threshold",
            ]
        )

    return (
        pd.DataFrame(
            rows
        )
        .sort_values(
            [
                "Absolute_Correlation",
                "Descriptor_A",
                "Descriptor_B",
            ],
            ascending=[
                False,
                True,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )


def create_descriptor_qc_flag_table(
    registry,
    missingness_summary,
    constant_descriptors,
    near_zero_variance,
    high_correlation_pairs,
):
    """
    One-row-per-descriptor descriptive QC table.

    Flags are informational only.
    """
    qc = registry[
        [
            "Descriptor_Name"
        ]
    ].copy()

    qc = qc.merge(
        missingness_summary[
            [
                "Descriptor_Name",
                "Nonfinite_Count",
                "Nonfinite_Percent",
            ]
        ],
        on="Descriptor_Name",
        how="left",
        validate="one_to_one",
    )

    constant_set = set(
        constant_descriptors[
            "Descriptor_Name"
        ].tolist()
    )

    nzv_set = set(
        near_zero_variance[
            "Descriptor_Name"
        ].tolist()
    )

    high_corr_counts = {}

    if not high_correlation_pairs.empty:
        for column in [
            "Descriptor_A",
            "Descriptor_B",
        ]:
            counts = (
                high_correlation_pairs[
                    column
                ]
                .value_counts()
                .to_dict()
            )

            for descriptor_name, count in counts.items():
                high_corr_counts[
                    descriptor_name
                ] = (
                    high_corr_counts.get(
                        descriptor_name,
                        0,
                    )
                    + int(
                        count
                    )
                )

    qc[
        "Constant_Descriptor"
    ] = qc[
        "Descriptor_Name"
    ].isin(
        constant_set
    )

    qc[
        "Near_Zero_Variance_Candidate"
    ] = qc[
        "Descriptor_Name"
    ].isin(
        nzv_set
    )

    qc[
        "High_Correlation_Pair_Count"
    ] = qc[
        "Descriptor_Name"
    ].map(
        high_corr_counts
    ).fillna(
        0
    ).astype(
        int
    )

    qc[
        "Part3_Action"
    ] = "AUDIT_ONLY_KEEP_RAW"

    return qc


def create_descriptor_part3_summary(
    descriptor_table,
    registry,
    missingness_summary,
    constant_descriptors,
    near_zero_variance,
    high_correlation_pairs,
):
    """
    Compact descriptor-QC summary.
    """
    descriptors_with_nonfinite = int(
        (
            missingness_summary[
                "Nonfinite_Count"
            ]
            > 0
        ).sum()
    )

    total_nonfinite_cells = int(
        missingness_summary[
            "Nonfinite_Count"
        ].sum()
    )

    compounds_with_nonfinite = 0

    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        registry,
    )

    numeric = (
        descriptor_table[
            descriptor_columns
        ]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
    )

    arr = numeric.to_numpy(
        dtype=float
    )

    nonfinite_row_mask = (
        ~np.isfinite(
            arr
        )
    ).any(
        axis=1
    )

    compounds_with_nonfinite = int(
        nonfinite_row_mask.sum()
    )

    return pd.DataFrame([
        {
            "Metric":
                "Unique compounds",
            "Value":
                len(
                    descriptor_table
                ),
        },
        {
            "Metric":
                "RDKit descriptors audited",
            "Value":
                len(
                    registry
                ),
        },
        {
            "Metric":
                "Total nonfinite descriptor cells",
            "Value":
                total_nonfinite_cells,
        },
        {
            "Metric":
                "Compounds with >=1 nonfinite descriptor",
            "Value":
                compounds_with_nonfinite,
        },
        {
            "Metric":
                "Descriptors with >=1 nonfinite value",
            "Value":
                descriptors_with_nonfinite,
        },
        {
            "Metric":
                "Constant descriptors",
            "Value":
                len(
                    constant_descriptors
                ),
        },
        {
            "Metric":
                "Near-zero-variance audit candidates",
            "Value":
                len(
                    near_zero_variance
                ),
        },
        {
            "Metric":
                "High-correlation audit pairs",
            "Value":
                len(
                    high_correlation_pairs
                ),
        },
        {
            "Metric":
                "Descriptors removed in Part 3",
            "Value":
                0,
        },
        {
            "Metric":
                "Compounds removed in Part 3",
            "Value":
                0,
        },
    ])



def build_descriptor_metadata_table(
    descriptor_registry,
    descriptor_missingness,
    constant_descriptors,
    near_zero_variance,
    high_correlation_pairs,
    rdkit_version,
):
    """
    Build one-row-per-descriptor metadata for the feature-engineering handoff.

    Full-dataset QC flags are descriptive only. Every descriptor remains included
    in the handoff because final pruning must be fitted on development/training
    data after the compound-wise split.
    """
    metadata = descriptor_registry.copy()

    metadata = metadata.merge(
        descriptor_missingness[
            [
                "Descriptor_Name",
                "Finite_Count",
                "NaN_Count",
                "Positive_Infinity_Count",
                "Negative_Infinity_Count",
                "Nonfinite_Count",
                "Nonfinite_Percent",
            ]
        ],
        on="Descriptor_Name",
        how="left",
        validate="one_to_one",
    )

    constant_set = set(
        constant_descriptors[
            "Descriptor_Name"
        ].tolist()
    )

    nzv_set = set(
        near_zero_variance[
            "Descriptor_Name"
        ].tolist()
    )

    high_corr_counts = {}

    if not high_correlation_pairs.empty:
        for column in [
            "Descriptor_A",
            "Descriptor_B",
        ]:
            counts = (
                high_correlation_pairs[
                    column
                ]
                .value_counts()
                .to_dict()
            )

            for descriptor_name, count in counts.items():
                high_corr_counts[
                    descriptor_name
                ] = (
                    high_corr_counts.get(
                        descriptor_name,
                        0,
                    )
                    + int(count)
                )

    metadata[
        "Constant_FullDataset_Audit"
    ] = metadata[
        "Descriptor_Name"
    ].isin(
        constant_set
    )

    metadata[
        "NearZeroVariance_FullDataset_Audit"
    ] = metadata[
        "Descriptor_Name"
    ].isin(
        nzv_set
    )

    metadata[
        "HighCorrelationPairCount_FullDataset_Audit"
    ] = (
        metadata[
            "Descriptor_Name"
        ]
        .map(
            high_corr_counts
        )
        .fillna(
            0
        )
        .astype(
            int
        )
    )

    metadata[
        "Included_In_FeatureEngineering_Handoff"
    ] = True

    metadata[
        "RDKit_Version"
    ] = str(
        rdkit_version
    )

    metadata[
        "Preprocessing_Decision_Stage"
    ] = (
        "Notebook 05 development/training data only"
    )

    metadata[
        "Part4_Note"
    ] = (
        "Raw descriptor retained. Full-dataset QC flags are audit-only."
    )

    return metadata


def validate_descriptor_handoff(
    phase6_df,
    descriptor_table,
    descriptor_registry,
    expected_measurement_rows=10202,
    expected_unique_compounds=1276,
):
    """
    Strict consistency checks before descriptors are handed to Notebook 04.

    Checks:
    - exact Compound_ID set equality between Phase-6 measurements and descriptor table
    - no duplicate descriptor Compound_ID
    - all descriptor columns present and numeric
    - expected row counts
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        descriptor_registry,
    )

    phase6_ids = set(
        phase6_df[
            "Compound_ID"
        ]
        .dropna()
        .astype(str)
    )

    descriptor_ids = set(
        descriptor_table[
            "Compound_ID"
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

    checks = pd.DataFrame([
        {
            "Check":
                "Phase-6 measurement row count",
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
                "Phase-6 unique Compound_ID count",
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
                "Descriptor row count",
            "Observed":
                len(descriptor_table),
            "Expected":
                expected_unique_compounds,
            "Pass":
                len(descriptor_table)
                == expected_unique_compounds,
        },
        {
            "Check":
                "Descriptor unique Compound_ID count",
            "Observed":
                descriptor_table[
                    "Compound_ID"
                ].nunique(
                    dropna=True
                ),
            "Expected":
                expected_unique_compounds,
            "Pass":
                descriptor_table[
                    "Compound_ID"
                ].nunique(
                    dropna=True
                )
                == expected_unique_compounds,
        },
        {
            "Check":
                "Duplicate descriptor Compound_ID rows",
            "Observed":
                int(
                    descriptor_table[
                        "Compound_ID"
                    ]
                    .duplicated()
                    .sum()
                ),
            "Expected":
                0,
            "Pass":
                not descriptor_table[
                    "Compound_ID"
                ]
                .duplicated()
                .any(),
        },
        {
            "Check":
                "Phase-6 IDs missing descriptors",
            "Observed":
                len(
                    missing_descriptor_ids
                ),
            "Expected":
                0,
            "Pass":
                len(
                    missing_descriptor_ids
                )
                == 0,
        },
        {
            "Check":
                "Descriptor IDs absent from Phase-6",
            "Observed":
                len(
                    extra_descriptor_ids
                ),
            "Expected":
                0,
            "Pass":
                len(
                    extra_descriptor_ids
                )
                == 0,
        },
        {
            "Check":
                "Descriptor columns present",
            "Observed":
                len(
                    descriptor_columns
                ),
            "Expected":
                len(
                    descriptor_registry
                ),
            "Pass":
                len(
                    descriptor_columns
                )
                == len(
                    descriptor_registry
                ),
        },
        {
            "Check":
                "Non-numeric descriptor columns",
            "Observed":
                sum(
                    not pd.api.types.is_numeric_dtype(
                        descriptor_table[
                            column
                        ]
                    )
                    for column in descriptor_columns
                ),
            "Expected":
                0,
            "Pass":
                all(
                    pd.api.types.is_numeric_dtype(
                        descriptor_table[
                            column
                        ]
                    )
                    for column in descriptor_columns
                ),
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
    )


def build_descriptor_handoff_table(
    descriptor_table,
    descriptor_registry,
):
    """
    Return the exact raw descriptor matrix to be merged in Notebook 04.

    No descriptor is removed or imputed here.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        descriptor_registry,
    )

    return (
        descriptor_table[
            [
                "Compound_ID",
                *descriptor_columns,
            ]
        ]
        .copy()
        .sort_values(
            "Compound_ID"
        )
        .reset_index(
            drop=True
        )
    )


def build_descriptor_identity_export(
    descriptor_table,
    descriptor_registry,
):
    """
    Identity + raw descriptor export for traceability.
    """
    descriptor_columns = get_descriptor_columns(
        descriptor_table,
        descriptor_registry,
    )

    identity_columns = [
        "Compound_ID",
        "Final_Preferred_Compound_Name",
        "Final_CAS",
        "Final_SMILES",
        "RDKit_Canonical_Isomeric_SMILES",
        "Final_Assigned_Group",
    ]

    return (
        descriptor_table[
            [
                *identity_columns,
                *descriptor_columns,
            ]
        ]
        .copy()
        .sort_values(
            "Compound_ID"
        )
        .reset_index(
            drop=True
        )
    )


def create_descriptor_handoff_summary(
    phase6_df,
    descriptor_handoff,
    descriptor_metadata,
    descriptor_missingness,
    constant_descriptors,
    near_zero_variance,
    high_correlation_pairs,
):
    """
    Final Notebook-03 descriptor handoff summary.
    """
    descriptor_columns = [
        column
        for column in descriptor_handoff.columns
        if column != "Compound_ID"
    ]

    nonfinite_total = int(
        descriptor_missingness[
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
                "Descriptor handoff rows",
            "Value":
                len(
                    descriptor_handoff
                ),
        },
        {
            "Metric":
                "Descriptor columns handed to Notebook 04",
            "Value":
                len(
                    descriptor_columns
                ),
        },
        {
            "Metric":
                "Descriptors included in handoff",
            "Value":
                int(
                    descriptor_metadata[
                        "Included_In_FeatureEngineering_Handoff"
                    ].sum()
                ),
        },
        {
            "Metric":
                "Nonfinite descriptor cells retained for later preprocessing",
            "Value":
                nonfinite_total,
        },
        {
            "Metric":
                "Constant descriptors flagged in full-dataset audit",
            "Value":
                len(
                    constant_descriptors
                ),
        },
        {
            "Metric":
                "Near-zero-variance candidates flagged in full-dataset audit",
            "Value":
                len(
                    near_zero_variance
                ),
        },
        {
            "Metric":
                "High-correlation pairs flagged in full-dataset audit",
            "Value":
                len(
                    high_correlation_pairs
                ),
        },
        {
            "Metric":
                "Descriptors removed before Notebook 04",
            "Value":
                0,
        },
        {
            "Metric":
                "Compounds removed in Notebook 03",
            "Value":
                0,
        },
    ])
