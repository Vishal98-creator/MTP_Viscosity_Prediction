import numpy as np
import pandas as pd
from rdkit import Chem

from .identity import (
    clean_text,
    normalize_name,
)


def _build_safe_lookup(
    compound_master,
    key_col,
    value_col="Compound_ID",
):
    """
    Build a one-to-one lookup using only keys that point to exactly one Compound_ID.

    Ambiguous keys are intentionally excluded from automatic matching.
    """
    working = compound_master[
        compound_master[key_col].notna()
    ].copy()

    counts = (
        working
        .groupby(
            key_col
        )[
            value_col
        ]
        .nunique()
    )

    safe_keys = counts[
        counts == 1
    ].index

    ambiguous_keys = counts[
        counts > 1
    ].index

    safe_lookup = (
        working[
            working[
                key_col
            ].isin(
                safe_keys
            )
        ]
        .drop_duplicates(
            subset=[
                key_col
            ]
        )
        .set_index(
            key_col
        )[
            value_col
        ]
    )

    ambiguous_rows = (
        working[
            working[
                key_col
            ].isin(
                ambiguous_keys
            )
        ]
        .sort_values(
            [
                key_col,
                value_col
            ]
        )
        .reset_index(drop=True)
    )

    return (
        safe_lookup,
        ambiguous_rows
    )


def _canonicalize_smiles_for_matching(
    value
):
    """
    Convert one raw SMILES value to RDKit canonical isomeric SMILES.

    Missing/invalid values return pd.NA.
    """
    if (
        pd.isna(value)
        or not str(value).strip()
    ):
        return pd.NA

    try:
        mol = Chem.MolFromSmiles(
            str(value).strip()
        )

        if mol is None:
            return pd.NA

        return Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )

    except Exception:
        return pd.NA


def prepare_measurement_identity_columns(
    measurements,
    name_col="Compound Name",
    cas_col="CAS Number",
    smiles_col="Canonical SMILES",
):
    """
    Preserve original measurement-master identity values and create conservative
    exact matching keys.

    Raw SMILES is canonicalized with RDKit before structural fallback matching.
    """
    df = measurements.copy()

    df[
        "Original_Compound_Name"
    ] = df[
        name_col
    ]

    df[
        "Original_CAS"
    ] = df[
        cas_col
    ]

    df[
        "Original_SMILES"
    ] = df[
        smiles_col
    ]

    df[
        "Name_Normalized"
    ] = normalize_name(
        df[
            "Original_Compound_Name"
        ]
    )

    df[
        "CAS_Normalized"
    ] = clean_text(
        df[
            "Original_CAS"
        ]
    )

    df[
        "SMILES_Normalized"
    ] = clean_text(
        df[
            "Original_SMILES"
        ]
    )

    df[
        "SMILES_RDKit_Isomeric"
    ] = (
        df[
            "Original_SMILES"
        ]
        .apply(
            _canonicalize_smiles_for_matching
        )
        .astype(
            "string"
        )
    )

    return df


def build_safe_alias_lookup(
    alias_table
):
    """
    Build a safe alias lookup.

    Any normalized alias pointing to more than one Compound_ID is excluded.
    """
    alias_counts = (
        alias_table
        .groupby(
            "Alias_Normalized"
        )[
            "Compound_ID"
        ]
        .nunique()
    )

    safe_aliases = alias_counts[
        alias_counts == 1
    ].index

    ambiguous_aliases = alias_counts[
        alias_counts > 1
    ].index

    safe = alias_table[
        alias_table[
            "Alias_Normalized"
        ].isin(
            safe_aliases
        )
    ].copy()

    type_priority = {
        "PREFERRED_NAME": 0,
        "SYNONYM": 1,
        "LEGACY_PREFERRED_NAME": 2,
        "LEGACY_SYNONYM": 3,
    }

    safe[
        "_Alias_Priority"
    ] = (
        safe[
            "Alias_Type"
        ]
        .map(
            type_priority
        )
        .fillna(99)
    )

    safe = (
        safe
        .sort_values(
            [
                "Alias_Normalized",
                "_Alias_Priority"
            ]
        )
        .drop_duplicates(
            subset=[
                "Alias_Normalized"
            ]
        )
        .drop(
            columns=
                "_Alias_Priority"
        )
        .reset_index(drop=True)
    )

    ambiguous = (
        alias_table[
            alias_table[
                "Alias_Normalized"
            ].isin(
                ambiguous_aliases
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

    return (
        safe,
        ambiguous
    )


def map_measurements_to_compounds(
    measurements,
    compound_master,
    alias_table,
):
    """
    Hierarchically map measurement rows to the FINAL corrected compound master.

    Matching order
    --------------
    1. exact final/legacy preferred-name or curated-synonym match
    2. for still-unmatched rows, evaluate unambiguous CAS and RDKit-canonical
       isomeric-SMILES candidates independently
    3. if CAS and SMILES both resolve and agree, use the consensus
    4. if only one resolves, use that unambiguous identifier
    5. if both resolve but disagree, leave the row unmatched for review

    IMPORTANT
    ---------
    Old measurement identifiers are matching evidence only. Once a row is linked
    to Compound_ID, final name/CAS/SMILES come from the corrected compound master.
    """
    df = prepare_measurement_identity_columns(
        measurements
    )

    df[
        "Compound_ID"
    ] = pd.NA

    df[
        "Identity_Match_Method"
    ] = pd.NA

    df[
        "Identity_Conflict_Reason"
    ] = pd.NA

    # ------------------------------------------------------------
    # 1. Final/legacy preferred name + curated synonym
    # ------------------------------------------------------------
    (
        safe_alias,
        ambiguous_alias
    ) = build_safe_alias_lookup(
        alias_table
    )

    alias_id_lookup = (
        safe_alias
        .set_index(
            "Alias_Normalized"
        )[
            "Compound_ID"
        ]
    )

    alias_type_lookup = (
        safe_alias
        .set_index(
            "Alias_Normalized"
        )[
            "Alias_Type"
        ]
    )

    df[
        "Compound_ID"
    ] = (
        df[
            "Name_Normalized"
        ]
        .map(
            alias_id_lookup
        )
    )

    alias_type = (
        df[
            "Name_Normalized"
        ]
        .map(
            alias_type_lookup
        )
    )

    method_labels = {
        "PREFERRED_NAME":
            "PREFERRED_NAME_EXACT",
        "SYNONYM":
            "SYNONYM_EXACT",
        "LEGACY_PREFERRED_NAME":
            "LEGACY_PREFERRED_NAME_EXACT",
        "LEGACY_SYNONYM":
            "LEGACY_SYNONYM_EXACT",
    }

    for alias_kind, method in method_labels.items():
        mask = (
            df[
                "Compound_ID"
            ].notna()
            &
            alias_type.eq(
                alias_kind
            )
        )

        df.loc[
            mask,
            "Identity_Match_Method"
        ] = method

    # ------------------------------------------------------------
    # 2. Build safe final CAS + RDKit-isomeric-SMILES lookups
    # ------------------------------------------------------------
    (
        cas_lookup,
        ambiguous_cas
    ) = _build_safe_lookup(
        compound_master,
        key_col=
            "CAS_Final"
    )

    (
        smiles_lookup,
        ambiguous_smiles
    ) = _build_safe_lookup(
        compound_master,
        key_col=
            "SMILES_Match_Key"
    )

    unresolved = (
        df[
            "Compound_ID"
        ].isna()
    )

    cas_candidate = (
        df[
            "CAS_Normalized"
        ]
        .map(
            cas_lookup
        )
    )

    smiles_candidate = (
        df[
            "SMILES_RDKit_Isomeric"
        ]
        .map(
            smiles_lookup
        )
    )

    both_candidates = (
        unresolved
        & cas_candidate.notna()
        & smiles_candidate.notna()
    )

    consensus = (
        both_candidates
        & cas_candidate.eq(
            smiles_candidate
        )
    )

    identifier_conflict = (
        both_candidates
        & ~cas_candidate.eq(
            smiles_candidate
        )
    )

    cas_only = (
        unresolved
        & cas_candidate.notna()
        & smiles_candidate.isna()
    )

    smiles_only = (
        unresolved
        & cas_candidate.isna()
        & smiles_candidate.notna()
    )

    df.loc[
        consensus,
        "Compound_ID"
    ] = cas_candidate[
        consensus
    ]

    df.loc[
        consensus,
        "Identity_Match_Method"
    ] = "CAS_SMILES_CONSENSUS"

    df.loc[
        cas_only,
        "Compound_ID"
    ] = cas_candidate[
        cas_only
    ]

    df.loc[
        cas_only,
        "Identity_Match_Method"
    ] = "CAS_EXACT"

    df.loc[
        smiles_only,
        "Compound_ID"
    ] = smiles_candidate[
        smiles_only
    ]

    df.loc[
        smiles_only,
        "Identity_Match_Method"
    ] = "SMILES_RDKIT_EXACT"

    df.loc[
        identifier_conflict,
        "Identity_Conflict_Reason"
    ] = "RAW_CAS_AND_SMILES_DISAGREE"

    df[
        "Identity_Match_Status"
    ] = np.where(
        df[
            "Compound_ID"
        ].notna(),
        "MATCHED",
        "UNMATCHED"
    )

    # ------------------------------------------------------------
    # Attach FINAL corrected identity values
    # ------------------------------------------------------------
    authoritative_columns = [
        "Compound_ID",
        "Preferred Compound Name",
        "CAS_Final",
        "SMILES_Final",
        "Molecular Formula",
        "Assigned_Group",
    ]

    df = df.merge(
        compound_master[
            authoritative_columns
        ],
        on=
            "Compound_ID",
        how=
            "left",
        validate=
            "many_to_one"
    )

    df = df.rename(
        columns={
            "Preferred Compound Name":
                "Final_Preferred_Compound_Name",
            "Molecular Formula":
                "Final_Molecular_Formula",
            "Assigned_Group":
                "Final_Assigned_Group",
        }
    )

    df[
        "CAS_Status"
    ] = _compare_original_to_final(
        original_series=
            df[
                "Original_CAS"
            ],
        final_series=
            df[
                "CAS_Final"
            ],
        matched_mask=
            df[
                "Identity_Match_Status"
            ].eq(
                "MATCHED"
            ),
        corrected_label=
            "CORRECTED_FROM_COMPOUND_MASTER",
        backfilled_label=
            "BACKFILLED_FROM_COMPOUND_MASTER",
    )

    df[
        "SMILES_Status"
    ] = _compare_original_to_final(
        original_series=
            df[
                "Original_SMILES"
            ],
        final_series=
            df[
                "SMILES_Final"
            ],
        matched_mask=
            df[
                "Identity_Match_Status"
            ].eq(
                "MATCHED"
            ),
        corrected_label=
            "CORRECTED_FROM_COMPOUND_MASTER",
        backfilled_label=
            "BACKFILLED_FROM_COMPOUND_MASTER",
    )

    audit_objects = {
        "ambiguous_aliases":
            ambiguous_alias,
        "ambiguous_smiles":
            ambiguous_smiles,
        "ambiguous_cas":
            ambiguous_cas,
        "identifier_conflicts":
            df[
                df[
                    "Identity_Conflict_Reason"
                ].notna()
            ].copy(),
    }

    return (
        df,
        audit_objects
    )


def _compare_original_to_final(
    original_series,
    final_series,
    matched_mask,
    corrected_label,
    backfilled_label,
):
    """
    Compare old measurement-master values to the final corrected value.
    """
    original = clean_text(
        original_series
    )

    final = clean_text(
        final_series
    )

    status = pd.Series(
        "UNMATCHED",
        index=
            original.index,
        dtype=
            "string"
    )

    final_missing = (
        matched_mask
        & final.isna()
    )

    backfilled = (
        matched_mask
        & original.isna()
        & final.notna()
    )

    verified = (
        matched_mask
        & original.notna()
        & final.notna()
        & original.eq(
            final
        )
    )

    corrected = (
        matched_mask
        & original.notna()
        & final.notna()
        & ~original.eq(
            final
        )
    )

    status.loc[
        final_missing
    ] = "FINAL_VALUE_MISSING"

    status.loc[
        backfilled
    ] = backfilled_label

    status.loc[
        verified
    ] = "VERIFIED"

    status.loc[
        corrected
    ] = corrected_label

    return status


def mapping_summary(
    mapped_df
):
    """
    Produce a compact identity-mapping audit.
    """
    match_counts = (
        mapped_df[
            "Identity_Match_Method"
        ]
        .fillna(
            "UNMATCHED"
        )
        .value_counts()
    )

    rows = [
        {
            "Metric":
                "Total measurement rows",
            "Count":
                len(mapped_df),
        },
        {
            "Metric":
                "Matched rows",
            "Count":
                int(
                    mapped_df[
                        "Identity_Match_Status"
                    ]
                    .eq(
                        "MATCHED"
                    )
                    .sum()
                ),
        },
        {
            "Metric":
                "Unmatched rows",
            "Count":
                int(
                    mapped_df[
                        "Identity_Match_Status"
                    ]
                    .eq(
                        "UNMATCHED"
                    )
                    .sum()
                ),
        },
        {
            "Metric":
                "Unique matched Compound_ID",
            "Count":
                int(
                    mapped_df[
                        "Compound_ID"
                    ]
                    .nunique(
                        dropna=True
                    )
                ),
        },
        {
            "Metric":
                "Identifier-conflict rows",
            "Count":
                int(
                    mapped_df[
                        "Identity_Conflict_Reason"
                    ]
                    .notna()
                    .sum()
                ),
        },
    ]

    for method, count in match_counts.items():
        rows.append({
            "Metric":
                f"Match method: {method}",
            "Count":
                int(count),
        })

    return pd.DataFrame(
        rows
    )
