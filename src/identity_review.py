import pandas as pd

from .identity import (
    normalize_name,
)

from .matching import (
    _compare_original_to_final,
)


_OVERRIDE_RULES = [
    (
        "Methyl isobutyl ketone",
        "CMPD_0416",
        "Common-name equivalence -> 4-Methyl-2-pentanone",
    ),
    (
        "Propyl formate",
        "CMPD_1121",
        "Traditional ester name -> propyl methanoate",
    ),
    (
        "Methyl acetate",
        "CMPD_0885",
        "Traditional ester name -> methyl ethanoate",
    ),
    (
        "Propyl acetate",
        "CMPD_1118",
        "Traditional ester name -> propyl ethanoate",
    ),
    (
        "2-Methylpyridine",
        "CMPD_0308",
        "Common-name equivalence -> 2-Picoline",
    ),
    (
        "Ethanolamine",
        "CMPD_0926",
        "Common-name equivalence -> Monoethanolamine",
    ),
    (
        "o-Nitrotoluene",
        "CMPD_0298",
        "o- notation -> 2-Nitrotoluene",
    ),
    (
        "m-Nitrotoluene",
        "CMPD_0385",
        "m- notation -> 3-Nitrotoluene",
    ),
    (
        "p-Nitrotoluene",
        "CMPD_0425",
        "p- notation -> 4-Nitrotoluene",
    ),
    (
        "n-Octyl alcohol",
        "CMPD_0144",
        "Straight-chain common name -> 1-Octanol",
    ),
    (
        "Phenylcyanide",
        "CMPD_0470",
        "Common-name equivalence -> Benzonitrile",
    ),
    (
        "n-Pentanol",
        "CMPD_0148",
        "Straight-chain common name -> 1-Pentanol",
    ),
    (
        "bis(methoxyethyl) ether",
        "CMPD_0634",
        "Common-name equivalence -> Diglyme",
    ),
    (
        "Hepty! thiolaurate",
        "CMPD_0774",
        "Obvious OCR/typing correction -> Heptyl thiolaurate",
    ),
    (
        "Cyclohexylamine",
        "CMPD_0554",
        "Spacing/name variant -> Cyclohexyl amine",
    ),
    (
        "Diethyl sulfide",
        "CMPD_0724",
        "Common-name equivalence -> ethyl sulfide",
    ),
    (
        "Ethyl phenylacetate",
        "CMPD_0717",
        "Spacing/name variant -> ethyl phenyl acetate",
    ),
    (
        "Methyl aniline",
        "CMPD_0971",
        "Common name -> N-Methyl aniline",
    ),
    (
        "Phenetol",
        "CMPD_1089",
        "Common-name spelling variant -> phenetole",
    ),
    (
        "Propyl propionate",
        "CMPD_1124",
        "Traditional ester name -> propyl propanoate",
    ),
    (
        "Sucrose (cane sugar)",
        "CMPD_1165",
        "Common-name qualifier -> Sucrose",
    ),
    (
        "Tetradecane",
        "CMPD_0999",
        "Straight-chain common name -> n-tetradecane",
    ),
    (
        "n-Propyl ether",
        "CMPD_1119",
        "Common-name equivalence -> propyl ether",
    ),
    (
        "m-Xylene (xylol)",
        "CMPD_0857",
        "m- notation/common-name qualifier -> m-xylene",
    ),
    (
        "p-Xylene (xylol)",
        "CMPD_1062",
        "p- notation/common-name qualifier -> p-xylene",
    ),
    (
        "o-Toluidine",
        "CMPD_0257",
        "o-toluidine -> 2-Methyl benzenamine",
    ),
    (
        "m-Toluidine",
        "CMPD_0354",
        "m-toluidine -> 3-Methyl benzenamine",
    ),
    (
        "p-Toluidine",
        "CMPD_0411",
        "p-toluidine -> 4-Methyl benzenamine",
    ),
    (
        "o-Phenetidine",
        "CMPD_0231",
        "o-phenetidine -> 2-Ethoxybenzenamine",
    ),
    (
        "m-Phenetidine",
        "CMPD_0339",
        "m-phenetidine -> 3-Ethoxy benzenamine",
    ),
    (
        "p-Phenetidine",
        "CMPD_0401",
        "p-phenetidine -> 4-Ethoxy benzenamine",
    ),
]


_UNRESOLVED_RULES = [
    (
        "Propyl bromide",
        "Name may correspond to more than one propyl bromide isomer without a sufficiently specific identifier.",
    ),
    (
        "Propyl chloride",
        "Name may correspond to more than one propyl chloride isomer without a sufficiently specific identifier.",
    ),
    (
        "Tetrachloroethane",
        "Isomer unspecified; more than one tetrachloroethane identity exists in the corrected master.",
    ),
    (
        "Trifluoro-2-methyl propanol",
        "Old name/SMILES does not uniquely agree with one corrected identity.",
    ),
]


def build_override_table():
    """
    Explicit high-confidence name-resolution rules for the current raw master.

    Target stable Compound_ID values are used instead of mutable display names.
    """
    return pd.DataFrame(
        _OVERRIDE_RULES,
        columns=[
            "Old_Master_Name",
            "Target_Compound_ID",
            "Resolution_Basis",
        ],
    )


def build_unresolved_review_table():
    """
    Explicit list of names intentionally left unresolved.
    """
    return pd.DataFrame(
        _UNRESOLVED_RULES,
        columns=[
            "Old_Master_Name",
            "Review_Reason",
        ],
    )


def validate_override_targets(
    override_table,
    compound_master,
):
    """
    Verify that every target stable Compound_ID exists exactly once.
    """
    target_counts = (
        compound_master[
            "Compound_ID"
        ]
        .value_counts()
    )

    preferred_name_lookup = (
        compound_master
        .set_index(
            "Compound_ID"
        )[
            "Preferred Compound Name"
        ]
        .to_dict()
    )

    rows = []

    for _, rule in override_table.iterrows():
        target_id = str(
            rule[
                "Target_Compound_ID"
            ]
        )

        count = int(
            target_counts.get(
                target_id,
                0
            )
        )

        rows.append({
            "Old_Master_Name":
                rule[
                    "Old_Master_Name"
                ],
            "Target_Compound_ID":
                target_id,
            "Target_Preferred_Name":
                preferred_name_lookup.get(
                    target_id,
                    pd.NA
                ),
            "Target_Row_Count":
                count,
            "Target_Validation":
                "PASS"
                if count == 1
                else "FAIL",
        })

    return pd.DataFrame(
        rows
    )


def apply_curated_identity_overrides(
    mapped_measurements,
    compound_master,
    override_table,
):
    """
    Apply only explicit override rules to rows that are still UNMATCHED.

    Final identity fields are always populated from the corrected compound master.
    """
    df = mapped_measurements.copy()

    rules = override_table.copy()

    rules[
        "Old_Name_Normalized"
    ] = (
        normalize_name(
            rules[
                "Old_Master_Name"
            ]
        )
    )

    target_lookup = (
        rules
        .set_index(
            "Old_Name_Normalized"
        )[
            "Target_Compound_ID"
        ]
    )

    reason_lookup = (
        rules
        .set_index(
            "Old_Name_Normalized"
        )[
            "Resolution_Basis"
        ]
    )

    unmatched = (
        df[
            "Identity_Match_Status"
        ].eq(
            "UNMATCHED"
        )
    )

    candidate_ids = (
        df.loc[
            unmatched,
            "Name_Normalized"
        ]
        .map(
            target_lookup
        )
    )

    applied_index = (
        candidate_ids[
            candidate_ids.notna()
        ].index
    )

    if len(
        applied_index
    ) == 0:
        return (
            df,
            pd.DataFrame()
        )

    df.loc[
        applied_index,
        "Compound_ID"
    ] = candidate_ids.loc[
        applied_index
    ]

    df.loc[
        applied_index,
        "Identity_Match_Status"
    ] = "MATCHED"

    df.loc[
        applied_index,
        "Identity_Match_Method"
    ] = "CURATED_NAME_OVERRIDE"

    df.loc[
        applied_index,
        "Identity_Conflict_Reason"
    ] = pd.NA

    authoritative = (
        compound_master
        .set_index(
            "Compound_ID"
        )
    )

    field_map = {
        "Preferred Compound Name":
            "Final_Preferred_Compound_Name",
        "CAS_Final":
            "CAS_Final",
        "SMILES_Final":
            "SMILES_Final",
        "Molecular Formula":
            "Final_Molecular_Formula",
        "Assigned_Group":
            "Final_Assigned_Group",
    }

    for source_column, output_column in field_map.items():
        df.loc[
            applied_index,
            output_column
        ] = (
            df.loc[
                applied_index,
                "Compound_ID"
            ]
            .map(
                authoritative[
                    source_column
                ]
            )
        )

    matched_mask = pd.Series(
        True,
        index=
            applied_index
    )

    df.loc[
        applied_index,
        "CAS_Status"
    ] = _compare_original_to_final(
        original_series=
            df.loc[
                applied_index,
                "Original_CAS"
            ],
        final_series=
            df.loc[
                applied_index,
                "CAS_Final"
            ],
        matched_mask=
            matched_mask,
        corrected_label=
            "CORRECTED_FROM_COMPOUND_MASTER",
        backfilled_label=
            "BACKFILLED_FROM_COMPOUND_MASTER",
    )

    df.loc[
        applied_index,
        "SMILES_Status"
    ] = _compare_original_to_final(
        original_series=
            df.loc[
                applied_index,
                "Original_SMILES"
            ],
        final_series=
            df.loc[
                applied_index,
                "SMILES_Final"
            ],
        matched_mask=
            matched_mask,
        corrected_label=
            "CORRECTED_FROM_COMPOUND_MASTER",
        backfilled_label=
            "BACKFILLED_FROM_COMPOUND_MASTER",
    )

    audit = (
        df.loc[
            applied_index,
            [
                "Record Id",
                "Original_Compound_Name",
                "Compound_ID",
                "Final_Preferred_Compound_Name",
                "Identity_Match_Method",
            ]
        ]
        .copy()
    )

    audit[
        "Resolution_Basis"
    ] = (
        df.loc[
            applied_index,
            "Name_Normalized"
        ]
        .map(
            reason_lookup
        )
        .values
    )

    return (
        df,
        audit
    )
