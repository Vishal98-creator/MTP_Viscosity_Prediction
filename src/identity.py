import pandas as pd
import re


def clean_text(series):
    """
    Remove leading/trailing spaces and convert empty-like strings to missing values.
    """
    return (
        series.astype("string")
        .str.strip()
        .replace({
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA
        })
    )


def normalize_cas(series):
    """
    Conservative CAS normalization.

    Final CAS values come from the identity-corrected compound master.
    """
    return clean_text(series)


def normalize_smiles(series):
    """
    Clean curated SMILES strings for display/audit.

    RDKit-canonical matching uses the dedicated RDKit identity column already
    stored in the corrected compound master.
    """
    return clean_text(series)


def normalize_name_value(value):
    """
    Normalize one chemical name only for exact name/alias matching.

    The displayed/original chemical name is never modified.
    """
    if pd.isna(value):
        return pd.NA

    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"\s*-\s*", "-", value)

    return value


def normalize_name(series):
    """
    Normalize a pandas Series of chemical names for exact matching.
    """
    return series.apply(normalize_name_value)


def assign_compound_ids(compound_df, prefix="CMPD"):
    """
    Legacy helper retained for compatibility.

    Notebook 01 no longer uses this function for the corrected master because
    stable Final_Compound_ID values were frozen by Notebook 00.
    """
    df = compound_df.copy().reset_index(drop=True)

    df["Compound_ID"] = [
        f"{prefix}_{i:04d}"
        for i in range(1, len(df) + 1)
    ]

    return df


def prepare_corrected_compound_master(corrected_df):
    """
    Validate and expose the final stable Compound_ID from Notebook 00.

    The corrected master must already be finalized:
    - Final_Compound_ID present and unique
    - no finalization blockers
    - all retained records ACTIVE

    No IDs are regenerated here.
    """
    df = corrected_df.copy().reset_index(drop=True)

    required = [
        "Legacy_Compound_ID",
        "Final_Compound_ID",
        "Preferred Compound Name",
        "CAS Number",
        "Canonical SMILES",
        "Record_Status",
        "Finalization_Blocker",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            "Corrected compound master is missing required columns: "
            + ", ".join(missing)
        )

    final_ids = clean_text(
        df["Final_Compound_ID"]
    )

    if final_ids.isna().any():
        raise ValueError(
            "Corrected compound master contains missing Final_Compound_ID values."
        )

    if final_ids.duplicated().any():
        raise ValueError(
            "Corrected compound master contains duplicate Final_Compound_ID values."
        )

    blockers = clean_text(
        df["Finalization_Blocker"]
    )

    if blockers.notna().any():
        raise ValueError(
            "Corrected compound master still contains finalization blockers."
        )

    statuses = clean_text(
        df["Record_Status"]
    )

    non_active = (
        statuses.notna()
        & ~statuses.eq("ACTIVE")
    )

    if non_active.any():
        bad_statuses = sorted(
            statuses[non_active]
            .dropna()
            .unique()
            .tolist()
        )

        raise ValueError(
            "Corrected compound master contains non-ACTIVE records: "
            + ", ".join(map(str, bad_statuses))
        )

    df["Compound_ID"] = final_ids

    return df


def split_synonyms(value):
    """
    Split curated synonym fields.

    Historical sheets used "|" while Notebook-00 corrections also introduced
    semicolon-separated aliases. Both delimiters are supported.
    """
    if pd.isna(value):
        return []

    return [
        item.strip()
        for item in re.split(r"[|;]", str(value))
        if item.strip()
    ]


def build_alias_table(
    compound_master,
    preferred_name_col="Preferred Compound Name",
    synonyms_col="Synonyms / Alternate Names",
    legacy_compound_master=None,
):
    """
    Build a long-format alias table for final Compound_ID values.

    Sources:
    1. final corrected preferred names
    2. final corrected synonyms
    3. legacy preferred names/synonyms for identities that retained the same
       stable legacy ID

    Legacy names are used only as matching aliases. They never override the final
    identity/properties stored in the corrected compound master.
    """
    records = []

    active_ids = set(
        compound_master[
            "Compound_ID"
        ]
        .dropna()
        .astype(str)
    )

    for _, row in compound_master.iterrows():
        compound_id = row["Compound_ID"]
        preferred_name = row.get(
            preferred_name_col
        )

        if pd.notna(preferred_name):
            records.append({
                "Compound_ID": compound_id,
                "Alias": preferred_name,
                "Alias_Type": "PREFERRED_NAME"
            })

        for synonym in split_synonyms(
            row.get(
                synonyms_col
            )
        ):
            records.append({
                "Compound_ID": compound_id,
                "Alias": synonym,
                "Alias_Type": "SYNONYM"
            })

    # Historical 1,282-row master is used only to preserve old names as aliases.
    if legacy_compound_master is not None:
        legacy = (
            legacy_compound_master
            .copy()
            .reset_index(drop=True)
        )

        if "Legacy_Compound_ID" not in legacy.columns:
            legacy["Legacy_Compound_ID"] = [
                f"CMPD_{i:04d}"
                for i in range(
                    1,
                    len(legacy) + 1
                )
            ]

        for _, row in legacy.iterrows():
            legacy_id = str(
                row[
                    "Legacy_Compound_ID"
                ]
            )

            # Retired merged IDs are already carried into survivor synonyms
            # by Notebook 00, so only active stable IDs are added here.
            if legacy_id not in active_ids:
                continue

            preferred_name = row.get(
                preferred_name_col
            )

            if pd.notna(preferred_name):
                records.append({
                    "Compound_ID": legacy_id,
                    "Alias": preferred_name,
                    "Alias_Type":
                        "LEGACY_PREFERRED_NAME",
                })

            for synonym in split_synonyms(
                row.get(
                    synonyms_col
                )
            ):
                records.append({
                    "Compound_ID": legacy_id,
                    "Alias": synonym,
                    "Alias_Type":
                        "LEGACY_SYNONYM",
                })

    alias_df = pd.DataFrame(
        records
    )

    alias_df[
        "Alias_Normalized"
    ] = normalize_name(
        alias_df[
            "Alias"
        ]
    )

    alias_df = (
        alias_df
        .dropna(
            subset=[
                "Alias_Normalized"
            ]
        )
        .drop_duplicates(
            subset=[
                "Compound_ID",
                "Alias_Normalized"
            ]
        )
        .reset_index(drop=True)
    )

    return alias_df


def find_alias_conflicts(alias_df):
    """
    Return aliases that map to more than one final Compound_ID.

    Such aliases must not be auto-matched later.
    """
    conflict_counts = (
        alias_df
        .groupby(
            "Alias_Normalized"
        )[
            "Compound_ID"
        ]
        .nunique()
    )

    conflict_aliases = conflict_counts[
        conflict_counts > 1
    ].index

    conflicts = (
        alias_df[
            alias_df[
                "Alias_Normalized"
            ].isin(
                conflict_aliases
            )
        ]
        .sort_values(
            [
                "Alias_Normalized",
                "Compound_ID"
            ]
        )
        .reset_index(drop=True)
    )

    return conflicts
