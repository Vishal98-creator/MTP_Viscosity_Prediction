
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PART1_SPLIT_CONFIG = {
    "test_size": 0.20,
    "random_state": 42,
    "stratify_column": "Final_Assigned_Group",
    "group_column": "Compound_ID",
    "development_label": "DEVELOPMENT",
    "final_test_label": "FINAL_TEST",
}


def build_unique_compound_split_table(
    df,
    id_col="Compound_ID",
    class_col="Final_Assigned_Group",
):
    """
    Build one row per retained compound for leakage-safe splitting.

    Checks that chemical class is internally consistent within every Compound_ID.
    """
    required = [
        id_col,
        class_col,
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            "Missing required split columns: "
            + ", ".join(missing)
        )

    if df[id_col].isna().any():
        raise ValueError(
            "Compound_ID contains missing values."
        )

    class_consistency = (
        df.groupby(
            id_col,
            dropna=False,
        )[class_col]
        .nunique(
            dropna=False
        )
    )

    inconsistent = class_consistency[
        class_consistency != 1
    ]

    consistency_audit = pd.DataFrame(
        {
            id_col:
                inconsistent.index,
            "Unique_Class_Count":
                inconsistent.values,
        }
    )

    if not consistency_audit.empty:
        raise ValueError(
            "Chemical-class inconsistency detected within Compound_ID."
        )

    compound_table = (
        df.groupby(
            id_col,
            as_index=False,
            dropna=False,
        )
        .agg(
            Final_Assigned_Group=(
                class_col,
                "first",
            ),
            Measurement_Count=(
                id_col,
                "size",
            ),
        )
        .sort_values(
            id_col
        )
        .reset_index(
            drop=True
        )
    )

    return (
        compound_table,
        consistency_audit,
    )


def create_stratified_compound_split(
    compound_table,
    test_size=0.20,
    random_state=42,
    id_col="Compound_ID",
    class_col="Final_Assigned_Group",
):
    """
    Split unique compounds into Development and untouched Final Test sets.

    Stratification is performed at the compound level using chemical class.
    Measurement rows are never split directly.
    """
    required = [
        id_col,
        class_col,
    ]

    missing = [
        column
        for column in required
        if column not in compound_table.columns
    ]

    if missing:
        raise KeyError(
            "Compound split table is missing: "
            + ", ".join(missing)
        )

    if compound_table[id_col].duplicated().any():
        raise ValueError(
            "Compound split table must contain one row per Compound_ID."
        )

    if compound_table[class_col].isna().any():
        raise ValueError(
            "Chemical class contains missing values in compound split table."
        )

    development, final_test = train_test_split(
        compound_table,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=compound_table[
            class_col
        ],
    )

    development = (
        development
        .copy()
        .sort_values(
            id_col
        )
        .reset_index(
            drop=True
        )
    )

    final_test = (
        final_test
        .copy()
        .sort_values(
            id_col
        )
        .reset_index(
            drop=True
        )
    )

    development[
        "Split"
    ] = "DEVELOPMENT"

    final_test[
        "Split"
    ] = "FINAL_TEST"

    assignments = (
        pd.concat(
            [
                development,
                final_test,
            ],
            ignore_index=True,
        )
        .sort_values(
            id_col
        )
        .reset_index(
            drop=True
        )
    )

    return (
        assignments,
        development,
        final_test,
    )


def apply_compound_split_to_measurements(
    df,
    assignments,
    id_col="Compound_ID",
):
    """
    Apply frozen compound-level split labels to all measurement rows.

    Returns full labeled data plus separate raw Development and Final Test tables.
    """
    split_lookup = assignments[
        [
            id_col,
            "Split",
        ]
    ].copy()

    if split_lookup[id_col].duplicated().any():
        raise ValueError(
            "Split assignments contain duplicate Compound_ID values."
        )

    labeled = df.merge(
        split_lookup,
        on=id_col,
        how="left",
        validate="many_to_one",
        indicator="_Split_Merge_Status",
    )

    if not labeled[
        "_Split_Merge_Status"
    ].eq(
        "both"
    ).all():
        raise ValueError(
            "At least one measurement row did not receive a split assignment."
        )

    labeled = labeled.drop(
        columns=[
            "_Split_Merge_Status",
        ]
    )

    development_measurements = (
        labeled[
            labeled[
                "Split"
            ].eq(
                "DEVELOPMENT"
            )
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    final_test_measurements = (
        labeled[
            labeled[
                "Split"
            ].eq(
                "FINAL_TEST"
            )
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    return (
        labeled,
        development_measurements,
        final_test_measurements,
    )


def create_compound_split_leakage_checks(
    source_df,
    assignments,
    development_compounds,
    final_test_compounds,
    labeled_measurements,
    development_measurements,
    final_test_measurements,
    expected_total_rows=10202,
    expected_total_compounds=1276,
    expected_development_compounds=1020,
    expected_final_test_compounds=256,
    id_col="Compound_ID",
    target_col="log10_Viscosity",
):
    """
    Mandatory Part-1 leakage and integrity checks.
    """
    development_ids = set(
        development_compounds[
            id_col
        ].astype(str)
    )

    final_test_ids = set(
        final_test_compounds[
            id_col
        ].astype(str)
    )

    source_ids = set(
        source_df[
            id_col
        ]
        .dropna()
        .astype(str)
    )

    assignment_ids = set(
        assignments[
            id_col
        ]
        .dropna()
        .astype(str)
    )

    overlap = development_ids & final_test_ids
    union_ids = development_ids | final_test_ids

    source_target = pd.to_numeric(
        source_df[
            target_col
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    labeled_target = pd.to_numeric(
        labeled_measurements[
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
            labeled_target
        )
        and np.allclose(
            source_target,
            labeled_target,
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
    )

    measurement_partition_count = (
        len(
            development_measurements
        )
        + len(
            final_test_measurements
        )
    )

    checks = pd.DataFrame([
        {
            "Check":
                "Total measurement rows preserved",
            "Observed":
                len(
                    labeled_measurements
                ),
            "Expected":
                expected_total_rows,
            "Pass":
                len(
                    labeled_measurements
                )
                == expected_total_rows,
        },
        {
            "Check":
                "Total unique compounds preserved",
            "Observed":
                len(
                    union_ids
                ),
            "Expected":
                expected_total_compounds,
            "Pass":
                len(
                    union_ids
                )
                == expected_total_compounds,
        },
        {
            "Check":
                "Development compound count",
            "Observed":
                len(
                    development_ids
                ),
            "Expected":
                expected_development_compounds,
            "Pass":
                len(
                    development_ids
                )
                == expected_development_compounds,
        },
        {
            "Check":
                "Final-test compound count",
            "Observed":
                len(
                    final_test_ids
                ),
            "Expected":
                expected_final_test_compounds,
            "Pass":
                len(
                    final_test_ids
                )
                == expected_final_test_compounds,
        },
        {
            "Check":
                "Development/final-test Compound_ID overlap",
            "Observed":
                len(
                    overlap
                ),
            "Expected":
                0,
            "Pass":
                len(
                    overlap
                )
                == 0,
        },
        {
            "Check":
                "All source Compound_ID assigned",
            "Observed":
                len(
                    assignment_ids
                ),
            "Expected":
                len(
                    source_ids
                ),
            "Pass":
                assignment_ids
                == source_ids,
        },
        {
            "Check":
                "Development + final-test rows equal total rows",
            "Observed":
                measurement_partition_count,
            "Expected":
                expected_total_rows,
            "Pass":
                measurement_partition_count
                == expected_total_rows,
        },
        {
            "Check":
                "Target log10_Viscosity unchanged after split labeling",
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
                "Every measurement row has exactly one split label",
            "Observed":
                int(
                    labeled_measurements[
                        "Split"
                    ]
                    .isin(
                        [
                            "DEVELOPMENT",
                            "FINAL_TEST",
                        ]
                    )
                    .sum()
                ),
            "Expected":
                expected_total_rows,
            "Pass":
                labeled_measurements[
                    "Split"
                ]
                .isin(
                    [
                        "DEVELOPMENT",
                        "FINAL_TEST",
                    ]
                )
                .all(),
        },
    ])

    overlap_audit = pd.DataFrame({
        "Compound_ID":
            sorted(
                overlap
            )
    })

    return (
        checks,
        overlap_audit,
    )


def create_compound_class_balance_table(
    compound_table,
    development_compounds,
    final_test_compounds,
    class_col="Final_Assigned_Group",
):
    """
    Compare chemical-class proportions at the compound level.

    Stratification is defined at this level.
    """
    tables = []

    for split_name, table in [
        (
            "ALL_COMPOUNDS",
            compound_table,
        ),
        (
            "DEVELOPMENT",
            development_compounds,
        ),
        (
            "FINAL_TEST",
            final_test_compounds,
        ),
    ]:
        counts = (
            table[
                class_col
            ]
            .value_counts(
                dropna=False
            )
            .rename_axis(
                class_col
            )
            .reset_index(
                name="Compound_Count"
            )
        )

        counts[
            "Compound_Percent"
        ] = (
            100.0
            * counts[
                "Compound_Count"
            ]
            / len(
                table
            )
        )

        counts[
            "Split"
        ] = split_name

        tables.append(
            counts
        )

    return (
        pd.concat(
            tables,
            ignore_index=True,
        )
        [
            [
                "Split",
                class_col,
                "Compound_Count",
                "Compound_Percent",
            ]
        ]
    )


def create_measurement_class_balance_table(
    source_df,
    development_measurements,
    final_test_measurements,
    class_col="Final_Assigned_Group",
):
    """
    Diagnostic class balance at the measurement-row level.

    This is not the stratification level and is not expected to be exactly 80/20.
    """
    tables = []

    for split_name, table in [
        (
            "ALL_MEASUREMENTS",
            source_df,
        ),
        (
            "DEVELOPMENT",
            development_measurements,
        ),
        (
            "FINAL_TEST",
            final_test_measurements,
        ),
    ]:
        counts = (
            table[
                class_col
            ]
            .value_counts(
                dropna=False
            )
            .rename_axis(
                class_col
            )
            .reset_index(
                name="Measurement_Count"
            )
        )

        counts[
            "Measurement_Percent"
        ] = (
            100.0
            * counts[
                "Measurement_Count"
            ]
            / len(
                table
            )
        )

        counts[
            "Split"
        ] = split_name

        tables.append(
            counts
        )

    return (
        pd.concat(
            tables,
            ignore_index=True,
        )
        [
            [
                "Split",
                class_col,
                "Measurement_Count",
                "Measurement_Percent",
            ]
        ]
    )


def create_part1_split_summary(
    source_df,
    compound_table,
    development_compounds,
    final_test_compounds,
    development_measurements,
    final_test_measurements,
):
    """
    Compact user/report-facing Part-1 split summary.
    """
    total_rows = len(
        source_df
    )

    total_compounds = len(
        compound_table
    )

    return pd.DataFrame([
        {
            "Metric":
                "Total measurement rows",
            "Value":
                total_rows,
        },
        {
            "Metric":
                "Total unique compounds",
            "Value":
                total_compounds,
        },
        {
            "Metric":
                "Development compounds",
            "Value":
                len(
                    development_compounds
                ),
        },
        {
            "Metric":
                "Final-test compounds",
            "Value":
                len(
                    final_test_compounds
                ),
        },
        {
            "Metric":
                "Development compound percent",
            "Value":
                100.0
                * len(
                    development_compounds
                )
                / total_compounds,
        },
        {
            "Metric":
                "Final-test compound percent",
            "Value":
                100.0
                * len(
                    final_test_compounds
                )
                / total_compounds,
        },
        {
            "Metric":
                "Development measurement rows",
            "Value":
                len(
                    development_measurements
                ),
        },
        {
            "Metric":
                "Final-test measurement rows",
            "Value":
                len(
                    final_test_measurements
                ),
        },
        {
            "Metric":
                "Development measurement percent",
            "Value":
                100.0
                * len(
                    development_measurements
                )
                / total_rows,
        },
        {
            "Metric":
                "Final-test measurement percent",
            "Value":
                100.0
                * len(
                    final_test_measurements
                )
                / total_rows,
        },
        {
            "Metric":
                "Compound overlap",
            "Value":
                len(
                    set(
                        development_compounds[
                            "Compound_ID"
                        ].astype(str)
                    )
                    & set(
                        final_test_compounds[
                            "Compound_ID"
                        ].astype(str)
                    )
                ),
        },
        {
            "Metric":
                "Random state",
            "Value":
                42,
        },
        {
            "Metric":
                "Requested final-test fraction",
            "Value":
                0.20,
        },
        {
            "Metric":
                "Stratification variable",
            "Value":
                "Final_Assigned_Group",
        },
        {
            "Metric":
                "Rows removed in Part 1",
            "Value":
                0,
        },
    ])


def create_part1_split_metadata():
    """
    Reproducibility metadata for the frozen outer split.
    """
    return pd.DataFrame([
        {
            "Parameter":
                "Split unit",
            "Value":
                "Unique Compound_ID",
        },
        {
            "Parameter":
                "Development fraction",
            "Value":
                0.80,
        },
        {
            "Parameter":
                "Final-test fraction",
            "Value":
                0.20,
        },
        {
            "Parameter":
                "Random state",
            "Value":
                42,
        },
        {
            "Parameter":
                "Stratification",
            "Value":
                "Final_Assigned_Group",
        },
        {
            "Parameter":
                "Development label",
            "Value":
                "DEVELOPMENT",
        },
        {
            "Parameter":
                "Final-test label",
            "Value":
                "FINAL_TEST",
        },
        {
            "Parameter":
                "Final-test policy",
            "Value":
                "Untouched during CV, preprocessing selection, model selection and tuning",
        },
    ])



PART2_CV_CONFIG = {
    "n_splits": 5,
    "shuffle": True,
    "random_state": 42,
    "group_column": "Compound_ID",
    "stratify_column": "Final_Assigned_Group",
}


def create_development_cv_fold_assignments(
    development_compounds,
    n_splits=5,
    random_state=42,
    id_col="Compound_ID",
    class_col="Final_Assigned_Group",
):
    """Create one validation-fold assignment per DEVELOPMENT compound."""
    from sklearn.model_selection import StratifiedKFold

    required = [id_col, class_col]
    missing = [c for c in required if c not in development_compounds.columns]
    if missing:
        raise KeyError("Development compound table is missing: " + ", ".join(missing))
    if development_compounds[id_col].duplicated().any():
        raise ValueError("Development compound table must contain one row per Compound_ID.")
    if development_compounds[class_col].isna().any():
        raise ValueError("Chemical class contains missing values in Development compounds.")

    work = development_compounds.copy().sort_values(id_col).reset_index(drop=True)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    work["CV_Fold"] = pd.Series(pd.NA, index=work.index, dtype="Int64")
    X_dummy = np.zeros((len(work), 1), dtype=float)
    y = work[class_col].astype(str)

    for fold_number, (_, validation_index) in enumerate(splitter.split(X_dummy, y), start=1):
        work.loc[validation_index, "CV_Fold"] = fold_number

    if work["CV_Fold"].isna().any():
        raise RuntimeError("At least one Development compound did not receive a CV fold.")
    work["CV_Fold"] = work["CV_Fold"].astype(int)
    return work


def apply_cv_folds_to_development_measurements(
    development_measurements,
    cv_assignments,
    id_col="Compound_ID",
):
    """Attach the compound-level CV fold label to every Development measurement row."""
    lookup = cv_assignments[[id_col, "CV_Fold"]].copy()
    if lookup[id_col].duplicated().any():
        raise ValueError("CV assignment table contains duplicate Compound_ID values.")
    labeled = development_measurements.merge(
        lookup,
        on=id_col,
        how="left",
        validate="many_to_one",
        indicator="_CV_Merge_Status",
    )
    if not labeled["_CV_Merge_Status"].eq("both").all():
        raise ValueError("At least one Development measurement row did not receive a CV fold.")
    return labeled.drop(columns=["_CV_Merge_Status"])


def create_cv_fold_summary(
    cv_assignments,
    development_measurements_with_cv,
    n_splits=5,
):
    rows = []
    total_compounds = len(cv_assignments)
    total_measurements = len(development_measurements_with_cv)
    for fold_number in range(1, n_splits + 1):
        val_compounds = cv_assignments[cv_assignments["CV_Fold"].eq(fold_number)]
        val_rows = development_measurements_with_cv[
            development_measurements_with_cv["CV_Fold"].eq(fold_number)
        ]
        rows.append({
            "CV_Fold": fold_number,
            "Training_Compound_Count": total_compounds - len(val_compounds),
            "Validation_Compound_Count": len(val_compounds),
            "Training_Measurement_Count": total_measurements - len(val_rows),
            "Validation_Measurement_Count": len(val_rows),
            "Validation_Compound_Percent": 100.0 * len(val_compounds) / total_compounds,
            "Validation_Measurement_Percent": 100.0 * len(val_rows) / total_measurements,
        })
    return pd.DataFrame(rows)


def create_cv_fold_class_balance(
    cv_assignments,
    n_splits=5,
    class_col="Final_Assigned_Group",
):
    rows=[]
    for fold_number in range(1,n_splits+1):
        fold=cv_assignments[cv_assignments["CV_Fold"].eq(fold_number)]
        counts=fold[class_col].value_counts(dropna=False).rename_axis(class_col).reset_index(name="Compound_Count")
        counts["Compound_Percent"] = 100.0 * counts["Compound_Count"] / len(fold)
        counts["CV_Fold"] = fold_number
        rows.append(counts)
    return pd.concat(rows,ignore_index=True)[["CV_Fold",class_col,"Compound_Count","Compound_Percent"]]


def create_cv_fold_measurement_class_balance(
    development_measurements_with_cv,
    n_splits=5,
    class_col="Final_Assigned_Group",
):
    rows=[]
    for fold_number in range(1,n_splits+1):
        fold=development_measurements_with_cv[development_measurements_with_cv["CV_Fold"].eq(fold_number)]
        counts=fold[class_col].value_counts(dropna=False).rename_axis(class_col).reset_index(name="Measurement_Count")
        counts["Measurement_Percent"] = 100.0 * counts["Measurement_Count"] / len(fold)
        counts["CV_Fold"] = fold_number
        rows.append(counts)
    return pd.concat(rows,ignore_index=True)[["CV_Fold",class_col,"Measurement_Count","Measurement_Percent"]]


def create_cv_leakage_checks(
    cv_assignments,
    development_measurements_with_cv,
    final_test_compounds,
    expected_development_compounds=1020,
    expected_development_rows=8037,
    n_splits=5,
    id_col="Compound_ID",
):
    dev_ids=set(cv_assignments[id_col].astype(str))
    test_ids=set(final_test_compounds[id_col].astype(str))
    test_overlap=dev_ids & test_ids
    observed_folds=set(cv_assignments["CV_Fold"].dropna().astype(int).unique().tolist())
    expected_folds=set(range(1,n_splits+1))

    per_fold=[]
    for fold_number in range(1,n_splits+1):
        val_ids=set(cv_assignments.loc[cv_assignments["CV_Fold"].eq(fold_number),id_col].astype(str))
        train_ids=dev_ids-val_ids
        overlap=train_ids & val_ids
        per_fold.append({
            "CV_Fold": fold_number,
            "Training_Compound_Count": len(train_ids),
            "Validation_Compound_Count": len(val_ids),
            "Train_Validation_Compound_Overlap": len(overlap),
            "Pass": len(overlap)==0,
        })
    per_fold_leakage=pd.DataFrame(per_fold)

    checks=pd.DataFrame([
        {"Check":"Development compound count","Observed":len(cv_assignments),"Expected":expected_development_compounds,"Pass":len(cv_assignments)==expected_development_compounds},
        {"Check":"Development measurement rows","Observed":len(development_measurements_with_cv),"Expected":expected_development_rows,"Pass":len(development_measurements_with_cv)==expected_development_rows},
        {"Check":"CV folds present","Observed":len(observed_folds),"Expected":n_splits,"Pass":observed_folds==expected_folds},
        {"Check":"Every Development compound has exactly one CV fold","Observed":int(cv_assignments["CV_Fold"].notna().sum()),"Expected":expected_development_compounds,"Pass":cv_assignments["CV_Fold"].notna().all() and not cv_assignments[id_col].duplicated().any()},
        {"Check":"Final-Test compounds present in CV assignments","Observed":len(test_overlap),"Expected":0,"Pass":len(test_overlap)==0},
        {"Check":"All Development measurement rows have CV fold","Observed":bool(development_measurements_with_cv["CV_Fold"].notna().all()),"Expected":True,"Pass":bool(development_measurements_with_cv["CV_Fold"].notna().all())},
        {"Check":"Per-fold train/validation compound overlap","Observed":int(per_fold_leakage["Train_Validation_Compound_Overlap"].sum()),"Expected":0,"Pass":per_fold_leakage["Pass"].all()},
    ])

    return checks, per_fold_leakage, pd.DataFrame({"Compound_ID":sorted(test_overlap)})


def create_part2_cv_metadata():
    return pd.DataFrame([
        {"Parameter":"CV scope","Value":"DEVELOPMENT only"},
        {"Parameter":"CV unit","Value":"Unique Compound_ID"},
        {"Parameter":"Number of folds","Value":5},
        {"Parameter":"Splitter","Value":"StratifiedKFold on one-row-per-compound DEVELOPMENT table"},
        {"Parameter":"Stratification","Value":"Final_Assigned_Group"},
        {"Parameter":"Shuffle","Value":True},
        {"Parameter":"Random state","Value":42},
        {"Parameter":"Final-Test policy","Value":"Excluded completely from CV fold creation"},
        {"Parameter":"Preprocessing fitting policy","Value":"Fit separately inside each CV training fold"},
    ])


def create_part2_cv_summary(
    cv_assignments,
    development_measurements_with_cv,
    final_test_compounds,
    n_splits=5,
):
    test_ids=set(final_test_compounds["Compound_ID"].astype(str))
    cv_ids=set(cv_assignments["Compound_ID"].astype(str))
    return pd.DataFrame([
        {"Metric":"Development compounds assigned to CV","Value":len(cv_assignments)},
        {"Metric":"Development measurement rows assigned to CV","Value":len(development_measurements_with_cv)},
        {"Metric":"Number of CV folds","Value":n_splits},
        {"Metric":"Compounds per validation fold","Value":int(len(cv_assignments)/n_splits)},
        {"Metric":"Final-Test compounds included in CV","Value":len(cv_ids & test_ids)},
        {"Metric":"Imputation performed in Part 2","Value":"NO"},
        {"Metric":"Chemical-class encoding performed in Part 2","Value":"NO"},
        {"Metric":"Feature scaling performed in Part 2","Value":"NO"},
        {"Metric":"Feature pruning performed in Part 2","Value":"NO"},
    ])



PART3_METADATA_COLUMNS = [
    "Record Id",
    "Compound_ID",
    "Final_Preferred_Compound_Name",
]

PART3_TARGET_COLUMN = "log10_Viscosity"
PART3_CATEGORICAL_COLUMN = "Final_Assigned_Group"


def infer_raw_feature_columns(
    raw_feature_table,
    metadata_columns=None,
    target_col=PART3_TARGET_COLUMN,
):
    """
    Infer predictor columns from a Notebook-04 raw Feature Set table.

    Identifiers and target are excluded explicitly.
    """
    if metadata_columns is None:
        metadata_columns = PART3_METADATA_COLUMNS

    excluded = set(
        [
            *metadata_columns,
            target_col,
        ]
    )

    predictors = [
        column
        for column in raw_feature_table.columns
        if column not in excluded
    ]

    if not predictors:
        raise ValueError(
            "No predictor columns were found in raw feature table."
        )

    return predictors


def split_numeric_and_categorical_columns(
    raw_feature_table,
    predictor_columns,
    categorical_column=PART3_CATEGORICAL_COLUMN,
):
    """
    Split raw predictors into numeric and categorical branches.

    Feature Set A has no categorical branch.
    Feature Sets B/C/D contain Final_Assigned_Group as the categorical predictor.
    """
    categorical_columns = [
        column
        for column in predictor_columns
        if column == categorical_column
    ]

    numeric_columns = [
        column
        for column in predictor_columns
        if column not in categorical_columns
    ]

    non_numeric_unexpected = [
        column
        for column in numeric_columns
        if not pd.api.types.is_numeric_dtype(
            raw_feature_table[
                column
            ]
        )
    ]

    if non_numeric_unexpected:
        raise TypeError(
            "Unexpected non-numeric predictor(s): "
            + ", ".join(
                non_numeric_unexpected
            )
        )

    return (
        numeric_columns,
        categorical_columns,
    )


def replace_numeric_nonfinite_with_nan(X):
    """
    Replace +inf and -inf with NaN.

    This transformation learns no parameter and is safe to apply identically
    inside training/validation/test pipelines.
    """
    if isinstance(
        X,
        pd.DataFrame,
    ):
        return X.replace(
            [
                np.inf,
                -np.inf,
            ],
            np.nan,
        )

    array = np.asarray(
        X,
        dtype=float,
    ).copy()

    array[
        ~np.isfinite(
            array
        )
    ] = np.nan

    return array


def _make_one_hot_encoder():
    """
    Construct a dense OneHotEncoder compatible with old/new scikit-learn APIs.
    """
    import inspect
    from sklearn.preprocessing import OneHotEncoder

    kwargs = {
        "handle_unknown":
            "ignore",
    }

    signature = inspect.signature(
        OneHotEncoder
    )

    if (
        "sparse_output"
        in signature.parameters
    ):
        kwargs[
            "sparse_output"
        ] = False
    else:
        kwargs[
            "sparse"
        ] = False

    return OneHotEncoder(
        **kwargs
    )


def _make_numeric_imputer():
    """
    Median imputation with compatibility for scikit-learn versions that support
    keep_empty_features.
    """
    import inspect
    from sklearn.impute import SimpleImputer

    kwargs = {
        "strategy":
            "median",
    }

    signature = inspect.signature(
        SimpleImputer
    )

    if (
        "keep_empty_features"
        in signature.parameters
    ):
        kwargs[
            "keep_empty_features"
        ] = True

    return SimpleImputer(
        **kwargs
    )


def build_leakage_safe_preprocessor(
    numeric_columns,
    categorical_columns,
):
    """
    Build the Part-3 preprocessing transformer.

    Numeric branch
    --------------
    1. +/-inf -> NaN
    2. SimpleImputer(strategy="median")

    Categorical branch
    ------------------
    1. SimpleImputer(strategy="most_frequent")
    2. OneHotEncoder(handle_unknown="ignore")

    IMPORTANT:
    This function only constructs the transformer.
    It must be FIT on a CV training fold, never on full Development or Final Test
    during model selection.

    Scaling and feature filtering are intentionally excluded until Part 4.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.impute import SimpleImputer

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                (
                    "nonfinite_to_nan",
                    FunctionTransformer(
                        replace_numeric_nonfinite_with_nan,
                        validate=False,
                        feature_names_out="one-to-one",
                    ),
                ),
                (
                    "median_imputer",
                    _make_numeric_imputer(),
                ),
            ]
        )

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                list(
                    numeric_columns
                ),
            )
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "categorical_imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                    ),
                ),
                (
                    "one_hot_encoder",
                    _make_one_hot_encoder(),
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                list(
                    categorical_columns
                ),
            )
        )

    if not transformers:
        raise ValueError(
            "No numeric or categorical columns were supplied."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def attach_cv_fold_to_raw_feature_table(
    raw_feature_table,
    cv_assignments,
    id_col="Compound_ID",
):
    """
    Restrict a raw Feature Set table to DEVELOPMENT compounds and attach CV_Fold.

    Final-Test compounds are excluded before any preprocessing pipeline is fitted.
    """
    lookup = cv_assignments[
        [
            id_col,
            "CV_Fold",
        ]
    ].copy()

    if lookup[
        id_col
    ].duplicated().any():
        raise ValueError(
            "CV assignment table contains duplicate Compound_ID values."
        )

    development_table = raw_feature_table.merge(
        lookup,
        on=id_col,
        how="inner",
        validate="many_to_one",
    )

    return development_table


def _dense_numeric_array(matrix):
    """
    Convert a transformed matrix to a dense float ndarray for validation.
    """
    try:
        from scipy import sparse

        if sparse.issparse(
            matrix
        ):
            return matrix.toarray().astype(
                float
            )
    except Exception:
        pass

    return np.asarray(
        matrix,
        dtype=float,
    )


def get_preprocessor_feature_names(
    fitted_preprocessor,
):
    """
    Return transformed feature names after fitting.
    """
    names = fitted_preprocessor.get_feature_names_out()

    return [
        str(
            name
        )
        for name in names
    ]


def get_fitted_one_hot_categories(
    fitted_preprocessor,
):
    """
    Extract learned categorical levels from a fitted Part-3 preprocessor.

    Returns an empty list for Feature Set A.
    """
    if (
        "categorical"
        not in fitted_preprocessor.named_transformers_
    ):
        return []

    categorical_pipeline = (
        fitted_preprocessor
        .named_transformers_[
            "categorical"
        ]
    )

    if categorical_pipeline == "drop":
        return []

    encoder = categorical_pipeline[
        "one_hot_encoder"
    ]

    categories = []

    for category_array in encoder.categories_:
        categories.extend(
            [
                str(
                    value
                )
                for value in category_array
            ]
        )

    return categories


def validate_preprocessing_inside_cv(
    development_feature_table,
    predictor_columns,
    numeric_columns,
    categorical_columns,
    feature_set_name,
    n_splits=5,
    target_col=PART3_TARGET_COLUMN,
    id_col="Compound_ID",
):
    """
    Fit Part-3 preprocessing separately inside each CV training fold and transform
    only that fold's validation rows.

    This is a leakage-safety validation, not model training.

    Returns
    -------
    fold_audit
        One row per CV fold.
    encoded_feature_audit
        Transformed feature names per fold.
    """
    rows = []
    feature_name_rows = []

    for fold_number in range(
        1,
        n_splits + 1,
    ):
        training = development_feature_table[
            ~development_feature_table[
                "CV_Fold"
            ].eq(
                fold_number
            )
        ].copy()

        validation = development_feature_table[
            development_feature_table[
                "CV_Fold"
            ].eq(
                fold_number
            )
        ].copy()

        train_ids = set(
            training[
                id_col
            ].astype(str)
        )

        validation_ids = set(
            validation[
                id_col
            ].astype(str)
        )

        overlap = (
            train_ids
            & validation_ids
        )

        X_train = training[
            predictor_columns
        ].copy()

        X_validation = validation[
            predictor_columns
        ].copy()

        preprocessor = (
            build_leakage_safe_preprocessor(
                numeric_columns=
                    numeric_columns,
                categorical_columns=
                    categorical_columns,
            )
        )

        X_train_transformed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        X_validation_transformed = (
            preprocessor.transform(
                X_validation
            )
        )

        train_array = _dense_numeric_array(
            X_train_transformed
        )

        validation_array = _dense_numeric_array(
            X_validation_transformed
        )

        transformed_feature_names = (
            get_preprocessor_feature_names(
                preprocessor
            )
        )

        learned_categories = (
            get_fitted_one_hot_categories(
                preprocessor
            )
        )

        train_nonfinite = int(
            (
                ~np.isfinite(
                    train_array
                )
            ).sum()
        )

        validation_nonfinite = int(
            (
                ~np.isfinite(
                    validation_array
                )
            ).sum()
        )

        rows.append({
            "Feature_Set":
                feature_set_name,
            "CV_Fold":
                fold_number,
            "Training_Compound_Count":
                len(
                    train_ids
                ),
            "Validation_Compound_Count":
                len(
                    validation_ids
                ),
            "Train_Validation_Compound_Overlap":
                len(
                    overlap
                ),
            "Training_Measurement_Count":
                len(
                    training
                ),
            "Validation_Measurement_Count":
                len(
                    validation
                ),
            "Raw_Predictor_Count":
                len(
                    predictor_columns
                ),
            "Numeric_Predictor_Count":
                len(
                    numeric_columns
                ),
            "Categorical_Predictor_Count":
                len(
                    categorical_columns
                ),
            "Transformed_Feature_Count":
                train_array.shape[
                    1
                ],
            "Training_Nonfinite_After_Preprocessing":
                train_nonfinite,
            "Validation_Nonfinite_After_Preprocessing":
                validation_nonfinite,
            "Learned_Categorical_Levels":
                " | ".join(
                    learned_categories
                ),
            "Pass":
                (
                    len(
                        overlap
                    )
                    == 0
                    and train_nonfinite
                    == 0
                    and validation_nonfinite
                    == 0
                    and train_array.shape[
                        1
                    ]
                    == validation_array.shape[
                        1
                    ]
                ),
        })

        for position, feature_name in enumerate(
            transformed_feature_names,
            start=1,
        ):
            feature_name_rows.append({
                "Feature_Set":
                    feature_set_name,
                "CV_Fold":
                    fold_number,
                "Transformed_Feature_Order":
                    position,
                "Transformed_Feature_Name":
                    feature_name,
            })

    return (
        pd.DataFrame(
            rows
        ),
        pd.DataFrame(
            feature_name_rows
        ),
    )


def create_part3_feature_manifest(
    feature_set_name,
    raw_feature_table,
    predictor_columns,
    numeric_columns,
    categorical_columns,
):
    """
    One-row-per-raw-predictor Part-3 preprocessing manifest.
    """
    rows = []

    for order, feature_name in enumerate(
        predictor_columns,
        start=1,
    ):
        is_categorical = (
            feature_name
            in categorical_columns
        )

        if is_categorical:
            preprocessing = (
                "most_frequent imputation -> one-hot encoding"
            )
            fit_scope = (
                "CV training fold only"
            )
        else:
            preprocessing = (
                "+/-inf to NaN -> median imputation"
            )
            fit_scope = (
                "median fitted on CV training fold only"
            )

        rows.append({
            "Feature_Set":
                feature_set_name,
            "Raw_Feature_Order":
                order,
            "Raw_Feature_Name":
                feature_name,
            "Raw_Data_Type":
                (
                    "categorical"
                    if is_categorical
                    else "numeric"
                ),
            "Part3_Preprocessing":
                preprocessing,
            "Fit_Scope":
                fit_scope,
            "Scaling_In_Part3":
                False,
            "Feature_Pruning_In_Part3":
                False,
        })

    return pd.DataFrame(
        rows
    )


def create_part3_pipeline_summary(
    feature_set_name,
    predictor_columns,
    numeric_columns,
    categorical_columns,
    cv_audit,
):
    """
    Compact summary for one Feature Set.
    """
    transformed_counts = sorted(
        cv_audit[
            "Transformed_Feature_Count"
        ]
        .unique()
        .tolist()
    )

    return {
        "Feature_Set":
            feature_set_name,
        "Raw_Predictor_Count":
            len(
                predictor_columns
            ),
        "Numeric_Predictor_Count":
            len(
                numeric_columns
            ),
        "Categorical_Predictor_Count":
            len(
                categorical_columns
            ),
        "Transformed_Feature_Counts_Across_Folds":
            " | ".join(
                [
                    str(
                        value
                    )
                    for value in transformed_counts
                ]
            ),
        "CV_Folds_Validated":
            int(
                cv_audit[
                    "CV_Fold"
                ].nunique()
            ),
        "All_CV_Preprocessing_Checks_Pass":
            bool(
                cv_audit[
                    "Pass"
                ].all()
            ),
        "Scaling_Performed":
            "NO",
        "Feature_Pruning_Performed":
            "NO",
        "Final_Test_Transformed":
            "NO",
    }



from sklearn.base import BaseEstimator, TransformerMixin


class TrainOnlyFeatureFilter(BaseEstimator, TransformerMixin):
    """
    Unsupervised feature filter fitted only on the current training data.

    Order of operations
    -------------------
    1. remove constant features;
    2. remove near-zero-variance features using dominant-value prevalence;
    3. remove highly correlated features using Spearman correlation.

    Correlation pruning is deterministic:
    features are evaluated in their existing manifest order and the earlier feature
    is retained when a later feature exceeds the absolute-correlation threshold.

    The target is never used.
    """

    def __init__(
        self,
        nzv_dominant_fraction=0.99,
        correlation_threshold=0.95,
    ):
        self.nzv_dominant_fraction = nzv_dominant_fraction
        self.correlation_threshold = correlation_threshold

    def fit(
        self,
        X,
        y=None,
    ):
        import numpy as np
        import pandas as pd

        array = np.asarray(
            X,
            dtype=float,
        )

        if array.ndim != 2:
            raise ValueError(
                "TrainOnlyFeatureFilter expects a 2D numeric matrix."
            )

        if not np.isfinite(
            array
        ).all():
            raise ValueError(
                "TrainOnlyFeatureFilter received NaN/inf. "
                "Imputation must occur before feature filtering."
            )

        n_rows, n_features = array.shape

        constant_indices = []
        nzv_indices = []

        for column_index in range(
            n_features
        ):
            values = array[
                :,
                column_index,
            ]

            unique_values, counts = np.unique(
                values,
                return_counts=True,
            )

            if len(
                unique_values
            ) <= 1:
                constant_indices.append(
                    column_index
                )
                continue

            dominant_fraction = float(
                counts.max()
                / n_rows
            )

            if (
                dominant_fraction
                >= self.nzv_dominant_fraction
            ):
                nzv_indices.append(
                    column_index
                )

        initially_removed = set(
            constant_indices
        ) | set(
            nzv_indices
        )

        candidate_indices = [
            index
            for index in range(
                n_features
            )
            if index not in initially_removed
        ]

        correlated_indices = []

        if len(
            candidate_indices
        ) > 1:
            candidate_df = pd.DataFrame(
                array[
                    :,
                    candidate_indices,
                ]
            )

            correlation = candidate_df.corr(
                method="spearman"
            ).to_numpy(
                dtype=float
            )

            kept_positions = []

            for current_position in range(
                len(
                    candidate_indices
                )
            ):
                should_drop = False

                for kept_position in kept_positions:
                    coefficient = correlation[
                        current_position,
                        kept_position,
                    ]

                    if (
                        np.isfinite(
                            coefficient
                        )
                        and abs(
                            coefficient
                        )
                        >= self.correlation_threshold
                    ):
                        should_drop = True
                        break

                if should_drop:
                    correlated_indices.append(
                        candidate_indices[
                            current_position
                        ]
                    )
                else:
                    kept_positions.append(
                        current_position
                    )

        removed_indices = set(
            constant_indices
        ) | set(
            nzv_indices
        ) | set(
            correlated_indices
        )

        support_mask = np.array(
            [
                index not in removed_indices
                for index in range(
                    n_features
                )
            ],
            dtype=bool,
        )

        if not support_mask.any():
            raise ValueError(
                "Feature filtering removed every predictor."
            )

        self.n_features_in_ = n_features
        self.constant_indices_ = np.array(
            constant_indices,
            dtype=int,
        )
        self.nzv_indices_ = np.array(
            nzv_indices,
            dtype=int,
        )
        self.correlated_indices_ = np.array(
            correlated_indices,
            dtype=int,
        )
        self.support_mask_ = support_mask
        self.selected_indices_ = np.flatnonzero(
            support_mask
        )

        return self

    def transform(
        self,
        X,
    ):
        import numpy as np

        if not hasattr(
            self,
            "support_mask_",
        ):
            raise RuntimeError(
                "TrainOnlyFeatureFilter must be fitted before transform."
            )

        array = np.asarray(
            X,
            dtype=float,
        )

        if array.shape[
            1
        ] != self.n_features_in_:
            raise ValueError(
                "Feature count differs from fitted feature filter."
            )

        return array[
            :,
            self.support_mask_,
        ]

    def fit_transform(
        self,
        X,
        y=None,
    ):
        return self.fit(
            X,
            y=y,
        ).transform(
            X
        )

    def get_support(
        self,
    ):
        if not hasattr(
            self,
            "support_mask_",
        ):
            raise RuntimeError(
                "TrainOnlyFeatureFilter must be fitted before get_support."
            )

        return self.support_mask_.copy()


def build_model_preprocessing_pipeline(
    numeric_columns,
    categorical_columns,
    scaled,
    nzv_dominant_fraction=0.99,
    correlation_threshold=0.95,
):
    """
    Construct the complete leakage-safe preprocessing branch for future models.

    scaled=False
        Tree-style branch: preprocessing + filtering, no StandardScaler.

    scaled=True
        Scale-sensitive branch: preprocessing + filtering + StandardScaler.

    The returned object must still be fitted only on a CV training fold or, after
    model selection, on the full Development set.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    preprocessor = (
        build_leakage_safe_preprocessor(
            numeric_columns=
                numeric_columns,
            categorical_columns=
                categorical_columns,
        )
    )

    steps = [
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "feature_filter",
            TrainOnlyFeatureFilter(
                nzv_dominant_fraction=
                    nzv_dominant_fraction,
                correlation_threshold=
                    correlation_threshold,
            ),
        ),
    ]

    if scaled:
        steps.append(
            (
                "scaler",
                StandardScaler(),
            )
        )

    return Pipeline(
        steps=steps
    )


def validate_feature_filtering_and_scaling_inside_cv(
    development_feature_table,
    predictor_columns,
    numeric_columns,
    categorical_columns,
    feature_set_name,
    n_splits=5,
    nzv_dominant_fraction=0.99,
    correlation_threshold=0.95,
    id_col="Compound_ID",
):
    """
    Validate train-only feature filtering and model-specific scaling inside every CV
    fold without touching Final Test.

    A fresh Part-3 preprocessor is fitted on each training fold.
    A fresh TrainOnlyFeatureFilter is then fitted on that training-fold transformed
    matrix. A StandardScaler is fitted only on the filtered training matrix for the
    scaled branch.
    """
    from sklearn.preprocessing import StandardScaler

    audit_rows = []
    feature_rows = []

    for fold_number in range(
        1,
        n_splits + 1,
    ):
        training = development_feature_table[
            ~development_feature_table[
                "CV_Fold"
            ].eq(
                fold_number
            )
        ].copy()

        validation = development_feature_table[
            development_feature_table[
                "CV_Fold"
            ].eq(
                fold_number
            )
        ].copy()

        train_ids = set(
            training[
                id_col
            ].astype(str)
        )

        validation_ids = set(
            validation[
                id_col
            ].astype(str)
        )

        overlap = (
            train_ids
            & validation_ids
        )

        X_train = training[
            predictor_columns
        ]

        X_validation = validation[
            predictor_columns
        ]

        preprocessor = (
            build_leakage_safe_preprocessor(
                numeric_columns=
                    numeric_columns,
                categorical_columns=
                    categorical_columns,
            )
        )

        train_preprocessed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        validation_preprocessed = (
            preprocessor.transform(
                X_validation
            )
        )

        train_preprocessed = _dense_numeric_array(
            train_preprocessed
        )

        validation_preprocessed = _dense_numeric_array(
            validation_preprocessed
        )

        prefilter_feature_names = (
            get_preprocessor_feature_names(
                preprocessor
            )
        )

        feature_filter = TrainOnlyFeatureFilter(
            nzv_dominant_fraction=
                nzv_dominant_fraction,
            correlation_threshold=
                correlation_threshold,
        )

        train_filtered = (
            feature_filter.fit_transform(
                train_preprocessed
            )
        )

        validation_filtered = (
            feature_filter.transform(
                validation_preprocessed
            )
        )

        support = (
            feature_filter.get_support()
        )

        selected_names = [
            prefilter_feature_names[
                index
            ]
            for index in np.flatnonzero(
                support
            )
        ]

        constant_names = [
            prefilter_feature_names[
                index
            ]
            for index in feature_filter.constant_indices_
        ]

        nzv_names = [
            prefilter_feature_names[
                index
            ]
            for index in feature_filter.nzv_indices_
        ]

        correlated_names = [
            prefilter_feature_names[
                index
            ]
            for index in feature_filter.correlated_indices_
        ]

        scaler = StandardScaler()

        train_scaled = scaler.fit_transform(
            train_filtered
        )

        validation_scaled = scaler.transform(
            validation_filtered
        )

        unscaled_train_nonfinite = int(
            (
                ~np.isfinite(
                    train_filtered
                )
            ).sum()
        )

        unscaled_validation_nonfinite = int(
            (
                ~np.isfinite(
                    validation_filtered
                )
            ).sum()
        )

        scaled_train_nonfinite = int(
            (
                ~np.isfinite(
                    train_scaled
                )
            ).sum()
        )

        scaled_validation_nonfinite = int(
            (
                ~np.isfinite(
                    validation_scaled
                )
            ).sum()
        )

        audit_rows.append({
            "Feature_Set":
                feature_set_name,
            "CV_Fold":
                fold_number,
            "Training_Compound_Count":
                len(
                    train_ids
                ),
            "Validation_Compound_Count":
                len(
                    validation_ids
                ),
            "Train_Validation_Compound_Overlap":
                len(
                    overlap
                ),
            "Prefilter_Feature_Count":
                train_preprocessed.shape[
                    1
                ],
            "Constant_Removed":
                len(
                    constant_names
                ),
            "NZV_Removed":
                len(
                    nzv_names
                ),
            "Correlation_Removed":
                len(
                    correlated_names
                ),
            "Selected_Feature_Count":
                train_filtered.shape[
                    1
                ],
            "Unscaled_Train_Nonfinite":
                unscaled_train_nonfinite,
            "Unscaled_Validation_Nonfinite":
                unscaled_validation_nonfinite,
            "Scaled_Train_Nonfinite":
                scaled_train_nonfinite,
            "Scaled_Validation_Nonfinite":
                scaled_validation_nonfinite,
            "Pass":
                (
                    len(
                        overlap
                    )
                    == 0
                    and train_filtered.shape[
                        1
                    ]
                    == validation_filtered.shape[
                        1
                    ]
                    and train_scaled.shape[
                        1
                    ]
                    == validation_scaled.shape[
                        1
                    ]
                    and unscaled_train_nonfinite
                    == 0
                    and unscaled_validation_nonfinite
                    == 0
                    and scaled_train_nonfinite
                    == 0
                    and scaled_validation_nonfinite
                    == 0
                ),
        })

        removed_reason_lookup = {}

        for feature_name in constant_names:
            removed_reason_lookup[
                feature_name
            ] = "CONSTANT"

        for feature_name in nzv_names:
            removed_reason_lookup[
                feature_name
            ] = "NEAR_ZERO_VARIANCE"

        for feature_name in correlated_names:
            removed_reason_lookup[
                feature_name
            ] = "HIGH_CORRELATION"

        for order, feature_name in enumerate(
            prefilter_feature_names,
            start=1,
        ):
            feature_rows.append({
                "Feature_Set":
                    feature_set_name,
                "CV_Fold":
                    fold_number,
                "Prefilter_Feature_Order":
                    order,
                "Prefilter_Feature_Name":
                    feature_name,
                "Selected":
                    feature_name
                    in selected_names,
                "Removal_Reason":
                    removed_reason_lookup.get(
                        feature_name,
                        "KEEP",
                    ),
            })

    return (
        pd.DataFrame(
            audit_rows
        ),
        pd.DataFrame(
            feature_rows
        ),
    )


def create_part4_model_branch_manifest():
    """
    Document which future model families should use the scaled vs unscaled branch.
    """
    return pd.DataFrame([
        {
            "Preprocessing_Branch":
                "UNSCALED",
            "Intended_Model_Families":
                "Random Forest | Gradient Boosting | XGBoost | LightGBM",
            "Pipeline":
                "impute/encode -> constant/NZV/correlation filtering",
            "Scaling":
                "NO",
        },
        {
            "Preprocessing_Branch":
                "SCALED",
            "Intended_Model_Families":
                "SVR | Ridge/Lasso/ElasticNet | KNN | Neural networks",
            "Pipeline":
                "impute/encode -> constant/NZV/correlation filtering -> StandardScaler",
            "Scaling":
                "YES — fit on CV training fold only",
        },
    ])


def create_part4_filtering_rules_manifest():
    """
    Document the fixed unsupervised feature-filtering rules.
    """
    return pd.DataFrame([
        {
            "Step":
                1,
            "Rule":
                "Constant feature removal",
            "Threshold":
                "unique values <= 1",
            "Fit_Scope":
                "CV training fold only",
            "Uses_Target":
                "NO",
        },
        {
            "Step":
                2,
            "Rule":
                "Near-zero-variance prevalence removal",
            "Threshold":
                "dominant value fraction >= 0.99, after constants",
            "Fit_Scope":
                "CV training fold only",
            "Uses_Target":
                "NO",
        },
        {
            "Step":
                3,
            "Rule":
                "Spearman correlation pruning",
            "Threshold":
                "|rho| >= 0.95",
            "Fit_Scope":
                "CV training fold only",
            "Uses_Target":
                "NO",
        },
        {
            "Step":
                4,
            "Rule":
                "Correlation tie-breaking",
            "Threshold":
                "retain earlier feature in fixed transformed-feature order",
            "Fit_Scope":
                "CV training fold only",
            "Uses_Target":
                "NO",
        },
    ])


def create_part4_summary(
    part4_cv_audit,
):
    """
    Compact Feature Set-level Part-4 summary.
    """
    rows = []

    for set_name in sorted(
        part4_cv_audit[
            "Feature_Set"
        ].unique()
    ):
        subset = part4_cv_audit[
            part4_cv_audit[
                "Feature_Set"
            ].eq(
                set_name
            )
        ]

        rows.append({
            "Feature_Set":
                set_name,
            "CV_Folds_Validated":
                subset[
                    "CV_Fold"
                ].nunique(),
            "Prefilter_Feature_Counts":
                " | ".join(
                    map(
                        str,
                        sorted(
                            subset[
                                "Prefilter_Feature_Count"
                            ]
                            .unique()
                            .tolist()
                        )
                    )
                ),
            "Selected_Feature_Count_Range":
                (
                    f"{int(subset['Selected_Feature_Count'].min())}"
                    f" to "
                    f"{int(subset['Selected_Feature_Count'].max())}"
                ),
            "Constant_Removed_Range":
                (
                    f"{int(subset['Constant_Removed'].min())}"
                    f" to "
                    f"{int(subset['Constant_Removed'].max())}"
                ),
            "NZV_Removed_Range":
                (
                    f"{int(subset['NZV_Removed'].min())}"
                    f" to "
                    f"{int(subset['NZV_Removed'].max())}"
                ),
            "Correlation_Removed_Range":
                (
                    f"{int(subset['Correlation_Removed'].min())}"
                    f" to "
                    f"{int(subset['Correlation_Removed'].max())}"
                ),
            "All_Filtering_Scaling_Checks_Pass":
                bool(
                    subset[
                        "Pass"
                    ].all()
                ),
            "Final_Test_Used":
                "NO",
        })

    return pd.DataFrame(
        rows
    )



def create_final_notebook05_validation_checks(
    feature_df,
    compound_split_assignments,
    development_compounds,
    final_test_compounds,
    development_cv_assignments,
    development_measurements_with_cv,
    part3_cv_audit,
    part4_cv_audit,
    expected_total_rows=10202,
    expected_total_compounds=1276,
    expected_development_compounds=1020,
    expected_final_test_compounds=256,
    expected_development_rows=8037,
    expected_final_test_rows=2165,
):
    """
    Final integrity/leakage gate for Notebook 05.
    """
    all_ids = set(
        feature_df[
            "Compound_ID"
        ].astype(str)
    )

    dev_ids = set(
        development_compounds[
            "Compound_ID"
        ].astype(str)
    )

    test_ids = set(
        final_test_compounds[
            "Compound_ID"
        ].astype(str)
    )

    cv_ids = set(
        development_cv_assignments[
            "Compound_ID"
        ].astype(str)
    )

    assignment_ids = set(
        compound_split_assignments[
            "Compound_ID"
        ].astype(str)
    )

    development_rows = int(
        feature_df[
            "Compound_ID"
        ]
        .astype(str)
        .isin(
            dev_ids
        )
        .sum()
    )

    final_test_rows = int(
        feature_df[
            "Compound_ID"
        ]
        .astype(str)
        .isin(
            test_ids
        )
        .sum()
    )

    fold_labels = set(
        development_cv_assignments[
            "CV_Fold"
        ]
        .astype(int)
        .unique()
        .tolist()
    )

    checks = pd.DataFrame([
        {
            "Check":
                "Total measurement rows",
            "Observed":
                len(
                    feature_df
                ),
            "Expected":
                expected_total_rows,
            "Pass":
                len(
                    feature_df
                )
                == expected_total_rows,
        },
        {
            "Check":
                "Total unique compounds",
            "Observed":
                len(
                    all_ids
                ),
            "Expected":
                expected_total_compounds,
            "Pass":
                len(
                    all_ids
                )
                == expected_total_compounds,
        },
        {
            "Check":
                "Development compounds",
            "Observed":
                len(
                    dev_ids
                ),
            "Expected":
                expected_development_compounds,
            "Pass":
                len(
                    dev_ids
                )
                == expected_development_compounds,
        },
        {
            "Check":
                "Final-test compounds",
            "Observed":
                len(
                    test_ids
                ),
            "Expected":
                expected_final_test_compounds,
            "Pass":
                len(
                    test_ids
                )
                == expected_final_test_compounds,
        },
        {
            "Check":
                "Development measurement rows",
            "Observed":
                development_rows,
            "Expected":
                expected_development_rows,
            "Pass":
                development_rows
                == expected_development_rows,
        },
        {
            "Check":
                "Final-test measurement rows",
            "Observed":
                final_test_rows,
            "Expected":
                expected_final_test_rows,
            "Pass":
                final_test_rows
                == expected_final_test_rows,
        },
        {
            "Check":
                "Development/Test Compound_ID overlap",
            "Observed":
                len(
                    dev_ids
                    & test_ids
                ),
            "Expected":
                0,
            "Pass":
                len(
                    dev_ids
                    & test_ids
                )
                == 0,
        },
        {
            "Check":
                "Development/Test union equals all compounds",
            "Observed":
                len(
                    dev_ids
                    | test_ids
                ),
            "Expected":
                expected_total_compounds,
            "Pass":
                (
                    dev_ids
                    | test_ids
                )
                == all_ids,
        },
        {
            "Check":
                "Split assignment IDs equal all compounds",
            "Observed":
                len(
                    assignment_ids
                ),
            "Expected":
                expected_total_compounds,
            "Pass":
                assignment_ids
                == all_ids,
        },
        {
            "Check":
                "CV assignment compounds",
            "Observed":
                len(
                    cv_ids
                ),
            "Expected":
                expected_development_compounds,
            "Pass":
                cv_ids
                == dev_ids,
        },
        {
            "Check":
                "Final-test compounds included in CV",
            "Observed":
                len(
                    cv_ids
                    & test_ids
                ),
            "Expected":
                0,
            "Pass":
                len(
                    cv_ids
                    & test_ids
                )
                == 0,
        },
        {
            "Check":
                "CV fold labels",
            "Observed":
                " | ".join(
                    map(
                        str,
                        sorted(
                            fold_labels
                        )
                    )
                ),
            "Expected":
                "1 | 2 | 3 | 4 | 5",
            "Pass":
                fold_labels
                == {
                    1,
                    2,
                    3,
                    4,
                    5,
                },
        },
        {
            "Check":
                "Development rows with CV fold",
            "Observed":
                len(
                    development_measurements_with_cv
                ),
            "Expected":
                expected_development_rows,
            "Pass":
                (
                    len(
                        development_measurements_with_cv
                    )
                    == expected_development_rows
                    and development_measurements_with_cv[
                        "CV_Fold"
                    ]
                    .notna()
                    .all()
                ),
        },
        {
            "Check":
                "Part-3 fold/pipeline validations",
            "Observed":
                int(
                    part3_cv_audit[
                        "Pass"
                    ].sum()
                ),
            "Expected":
                20,
            "Pass":
                (
                    len(
                        part3_cv_audit
                    )
                    == 20
                    and part3_cv_audit[
                        "Pass"
                    ].all()
                ),
        },
        {
            "Check":
                "Part-4 filtering/scaling validations",
            "Observed":
                int(
                    part4_cv_audit[
                        "Pass"
                    ].sum()
                ),
            "Expected":
                20,
            "Pass":
                (
                    len(
                        part4_cv_audit
                    )
                    == 20
                    and part4_cv_audit[
                        "Pass"
                    ].all()
                ),
        },
    ])

    return checks


def validate_raw_feature_set_handoff(
    raw_feature_tables,
    expected_predictor_counts=None,
    expected_rows=10202,
    expected_compounds=1276,
):
    """
    Final validation of Notebook-04 raw Feature Set inputs used by Notebook 06.

    These tables remain pre-split/preprocessing source tables. Split/fold membership
    is supplied by the frozen Notebook-05 assignment files.
    """
    if expected_predictor_counts is None:
        expected_predictor_counts = {
            "A": 219,
            "B": 220,
            "C": 226,
            "D": 227,
        }

    rows = []

    for set_name in [
        "A",
        "B",
        "C",
        "D",
    ]:
        table = raw_feature_tables[
            set_name
        ]

        predictors = (
            infer_raw_feature_columns(
                table
            )
        )

        one_hot_like = [
            column
            for column in table.columns
            if (
                column.startswith(
                    "numeric__"
                )
                or column.startswith(
                    "categorical__"
                )
                or column.startswith(
                    "scaled__"
                )
            )
        ]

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
            "Raw_Predictor_Count":
                len(
                    predictors
                ),
            "Expected_Predictor_Count":
                expected_predictor_counts[
                    set_name
                ],
            "Preprocessed_Columns_Present":
                len(
                    one_hot_like
                ),
            "Pass":
                (
                    len(
                        table
                    )
                    == expected_rows
                    and table[
                        "Compound_ID"
                    ].nunique(
                        dropna=True
                    )
                    == expected_compounds
                    and len(
                        predictors
                    )
                    == expected_predictor_counts[
                        set_name
                    ]
                    and len(
                        one_hot_like
                    )
                    == 0
                ),
        })

    return pd.DataFrame(
        rows
    )


def create_modeling_handoff_manifest():
    """
    File-level contract for Notebook 06 and later modeling notebooks.
    """
    return pd.DataFrame([
        {
            "Artifact":
                "Feature Set A raw",
            "Path":
                "data/features/04_feature_set_A_raw.csv",
            "Use":
                "Raw predictors + target; apply frozen split/CV assignments",
        },
        {
            "Artifact":
                "Feature Set B raw",
            "Path":
                "data/features/04_feature_set_B_raw.csv",
            "Use":
                "Raw predictors + categorical class + target",
        },
        {
            "Artifact":
                "Feature Set C raw",
            "Path":
                "data/features/04_feature_set_C_raw.csv",
            "Use":
                "Raw predictors + class + thermophysical features + target",
        },
        {
            "Artifact":
                "Feature Set D raw",
            "Path":
                "data/features/04_feature_set_D_raw.csv",
            "Use":
                "Raw predictors + class + thermophysical + DeltaHvap + target",
        },
        {
            "Artifact":
                "Frozen outer split",
            "Path":
                "data/modeling/05_compound_split_assignments.csv",
            "Use":
                "Map each Compound_ID to DEVELOPMENT or FINAL_TEST",
        },
        {
            "Artifact":
                "Frozen Development CV folds",
            "Path":
                "data/modeling/05_cv_fold_assignments.csv",
            "Use":
                "Map each Development Compound_ID to validation fold 1-5",
        },
        {
            "Artifact":
                "Preprocessing implementation",
            "Path":
                "src/preprocessing.py",
            "Use":
                "Construct leakage-safe scaled/unscaled pipelines",
        },
        {
            "Artifact":
                "Feature-engineering manifest",
            "Path":
                "audit/feature_engineering/04_feature_manifest.csv",
            "Use":
                "Source/formula/type/order documentation for A-D predictors",
        },
        {
            "Artifact":
                "Notebook-05 final preprocessing specification",
            "Path":
                "audit/preprocessing/05_preprocessing_final_specification.csv",
            "Use":
                "Frozen split/CV/filtering/scaling rules",
        },
    ])


def create_preprocessing_final_specification():
    """
    Freeze all Notebook-05 methodology choices before modeling.
    """
    return pd.DataFrame([
        {
            "Stage":
                "Outer split",
            "Method":
                "Stratified compound-wise 80/20 split",
            "Parameters":
                "test_size=0.20; random_state=42; stratify=Final_Assigned_Group",
            "Fit_Scope":
                "1 row per unique Compound_ID",
        },
        {
            "Stage":
                "Inner CV",
            "Method":
                "5-fold stratified compound-wise CV",
            "Parameters":
                "n_splits=5; shuffle=True; random_state=42",
            "Fit_Scope":
                "DEVELOPMENT compounds only",
        },
        {
            "Stage":
                "Numeric nonfinite handling",
            "Method":
                "+/-inf -> NaN",
            "Parameters":
                "deterministic",
            "Fit_Scope":
                "Applied identically inside pipeline",
        },
        {
            "Stage":
                "Numeric imputation",
            "Method":
                "SimpleImputer median",
            "Parameters":
                "strategy=median",
            "Fit_Scope":
                "CV training fold only",
        },
        {
            "Stage":
                "Categorical imputation",
            "Method":
                "SimpleImputer most_frequent",
            "Parameters":
                "strategy=most_frequent",
            "Fit_Scope":
                "CV training fold only",
        },
        {
            "Stage":
                "Chemical-class encoding",
            "Method":
                "OneHotEncoder",
            "Parameters":
                "handle_unknown=ignore",
            "Fit_Scope":
                "CV training fold only",
        },
        {
            "Stage":
                "Constant filtering",
            "Method":
                "TrainOnlyFeatureFilter",
            "Parameters":
                "unique values <= 1",
            "Fit_Scope":
                "CV training fold only",
        },
        {
            "Stage":
                "Near-zero-variance filtering",
            "Method":
                "dominant-value prevalence",
            "Parameters":
                "dominant fraction >= 0.99",
            "Fit_Scope":
                "CV training fold only",
        },
        {
            "Stage":
                "Correlation pruning",
            "Method":
                "Spearman",
            "Parameters":
                "|rho| >= 0.95; retain earlier feature in fixed transformed order",
            "Fit_Scope":
                "CV training fold only",
        },
        {
            "Stage":
                "Scaling branch",
            "Method":
                "StandardScaler",
            "Parameters":
                "for scale-sensitive models",
            "Fit_Scope":
                "CV training fold only",
        },
        {
            "Stage":
                "Unscaled branch",
            "Method":
                "No scaler",
            "Parameters":
                "for tree-style models",
            "Fit_Scope":
                "same train-only preprocessing/filtering",
        },
        {
            "Stage":
                "Final-test policy",
            "Method":
                "Locked untouched holdout",
            "Parameters":
                "no preprocessing fit/model selection/tuning",
            "Fit_Scope":
                "used only after model/configuration selection is complete",
        },
    ])


def create_model_family_preprocessing_map():
    """
    Recommended branch for the planned MTP-1 model families.
    """
    return pd.DataFrame([
        {
            "Model_Family":
                "Random Forest",
            "Preprocessing_Branch":
                "UNSCALED",
            "Reason":
                "Tree splits are not distance/scale based.",
        },
        {
            "Model_Family":
                "Gradient Boosting",
            "Preprocessing_Branch":
                "UNSCALED",
            "Reason":
                "Tree-based boosting does not require standardization.",
        },
        {
            "Model_Family":
                "XGBoost",
            "Preprocessing_Branch":
                "UNSCALED",
            "Reason":
                "Tree booster is scale-insensitive.",
        },
        {
            "Model_Family":
                "LightGBM",
            "Preprocessing_Branch":
                "UNSCALED",
            "Reason":
                "Tree booster is scale-insensitive.",
        },
        {
            "Model_Family":
                "SVR-RBF",
            "Preprocessing_Branch":
                "SCALED",
            "Reason":
                "Kernel distances are scale-sensitive.",
        },
        {
            "Model_Family":
                "Ridge/Lasso/ElasticNet",
            "Preprocessing_Branch":
                "SCALED",
            "Reason":
                "Regularization depends on comparable feature scales.",
        },

        {
            "Model_Family":
                "PLSRegression",
            "Preprocessing_Branch":
                "SCALED",
            "Reason":
                "PLS is a linear latent-variable baseline suited to correlated descriptor spaces; tune n_components inside Development CV.",
        },
    ])



def create_model_roster_manifest():
    """
    Frozen MTP-1 conventional descriptor-QSPR model roster for Notebook 06.
    """
    return pd.DataFrame([
        {"Model": "Ridge", "Category": "Linear baseline", "Branch": "SCALED"},
        {"Model": "LASSO", "Category": "Linear baseline", "Branch": "SCALED"},
        {"Model": "PLSRegression", "Category": "Linear latent-variable baseline", "Branch": "SCALED"},
        {"Model": "SVR-RBF", "Category": "Nonlinear kernel QSPR", "Branch": "SCALED"},
        {"Model": "Random Forest", "Category": "Nonlinear tree QSPR", "Branch": "UNSCALED"},
        {"Model": "Gradient Boosting", "Category": "Nonlinear boosting QSPR", "Branch": "UNSCALED"},
        {"Model": "XGBoost", "Category": "Nonlinear boosting QSPR", "Branch": "UNSCALED"},
        {"Model": "LightGBM", "Category": "Nonlinear boosting QSPR", "Branch": "UNSCALED"},
    ])


def create_notebook05_final_summary(
    final_validation_checks,
    raw_feature_set_handoff_checks,
):
    """
    Final user/report-facing Notebook-05 summary.
    """
    return pd.DataFrame([
        {
            "Metric":
                "Outer split frozen",
            "Value":
                "YES",
        },
        {
            "Metric":
                "Development compounds",
            "Value":
                1020,
        },
        {
            "Metric":
                "Final-test compounds",
            "Value":
                256,
        },
        {
            "Metric":
                "Development measurement rows",
            "Value":
                8037,
        },
        {
            "Metric":
                "Final-test measurement rows",
            "Value":
                2165,
        },
        {
            "Metric":
                "Development/Test compound overlap",
            "Value":
                0,
        },
        {
            "Metric":
                "CV folds frozen",
            "Value":
                5,
        },
        {
            "Metric":
                "Part-3 preprocessing validations passed",
            "Value":
                int(
                    final_validation_checks.loc[
                        final_validation_checks[
                            "Check"
                        ].eq(
                            "Part-3 fold/pipeline validations"
                        ),
                        "Observed",
                    ].iloc[
                        0
                    ]
                ),
        },
        {
            "Metric":
                "Part-4 filtering/scaling validations passed",
            "Value":
                int(
                    final_validation_checks.loc[
                        final_validation_checks[
                            "Check"
                        ].eq(
                            "Part-4 filtering/scaling validations"
                        ),
                        "Observed",
                    ].iloc[
                        0
                    ]
                ),
        },
        {
            "Metric":
                "Raw Feature Sets A-D handoff checks passed",
            "Value":
                int(
                    raw_feature_set_handoff_checks[
                        "Pass"
                    ].sum()
                ),
        },
        {
            "Metric":
                "Final Test transformed in Notebook 05",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Final Test used for model selection/tuning",
            "Value":
                "NO",
        },
        {
            "Metric":
                "Notebook 06 modeling handoff ready",
            "Value":
                "YES",
        },
    ])
