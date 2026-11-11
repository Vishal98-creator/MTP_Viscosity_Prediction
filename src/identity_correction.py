
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_MASTER_COLUMNS = [
    "Preferred Compound Name",
    "Synonyms / Alternate Names",
    "Molecular Formula",
    "CAS Number",
    "Canonical SMILES",
    "Total Rows in Master Sheet",
    "Original Name Rows Merged",
    "Original # Values",
    "Merge Reason",
    "Merge Policy",
    "Identity / SMILES Note",
    "Original QC Notes",
    "Source / Verification Notes",
    "Critical Temperature, Tc (K)",
    "Critical Pressure, Pc (MPa)",
    "Normal Boiling Point, NBP (K)",
    "ΔHvap @ NBP (kJ/mol)",
    "Reduced Temperature @ NBP, Tr",
    "Reduced Pressure @ NBP, Pr",
    "Property Status",
    "Property Source / Method",
    "Assigned_Group",
    "Classification_Reason",
    "Confidence",
]

PROPERTY_COLUMNS = [
    "Critical Temperature, Tc (K)",
    "Critical Pressure, Pc (MPa)",
    "Normal Boiling Point, NBP (K)",
    "ΔHvap @ NBP (kJ/mol)",
    "Reduced Temperature @ NBP, Tr",
    "Reduced Pressure @ NBP, Pr",
]


def _clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_name(value) -> str:
    """
    Conservative text normalization used only for duplicate-name screening.

    This does NOT define chemical identity.
    """
    text = _clean_text(value).lower()
    text = text.replace("α", "alpha").replace("β", "beta").replace("γ", "gamma")
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


def validate_cas_format(cas_value) -> bool:
    """
    Validate CAS formatting + check digit.

    Missing CAS returns False here and is handled separately.
    """
    cas = _clean_text(cas_value)
    if not cas:
        return False

    if not re.fullmatch(r"\d{2,7}-\d{2}-\d", cas):
        return False

    digits = cas.replace("-", "")
    check_digit = int(digits[-1])
    body = digits[:-1]

    total = 0
    for multiplier, digit in enumerate(reversed(body), start=1):
        total += multiplier * int(digit)

    return total % 10 == check_digit


def load_curated_master(
    workbook_path: Path | str,
    sheet_name: str = "Merged_Compounds_Final",
    expected_rows: int = 1282,
) -> pd.DataFrame:
    """
    Load the ORIGINAL curated unique-compound master.

    The workbook is treated as read-only input. No changes are written back to it.
    """
    workbook_path = Path(workbook_path)

    if not workbook_path.exists():
        raise FileNotFoundError(
            f"Curated master not found: {workbook_path}"
        )

    df = pd.read_excel(workbook_path, sheet_name=sheet_name)

    missing_columns = [
        c for c in REQUIRED_MASTER_COLUMNS
        if c not in df.columns
    ]
    if missing_columns:
        raise KeyError(
            "Merged_Compounds_Final is missing required columns: "
            + ", ".join(missing_columns)
        )

    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows in {sheet_name}, found {len(df)}."
        )

    df = df.copy()

    # Stable IDs for the original 1,282-row curated master.
    # These IDs must never be regenerated from a corrected/shrunken table.
    df.insert(
        0,
        "Legacy_Compound_ID",
        [f"CMPD_{i:04d}" for i in range(1, len(df) + 1)]
    )

    df.insert(
        1,
        "Legacy_Master_Row",
        np.arange(1, len(df) + 1, dtype=int)
    )

    return df


def add_rdkit_identity_columns(
    df: pd.DataFrame,
    smiles_col: str = "Canonical SMILES",
) -> pd.DataFrame:
    """
    Parse every SMILES with RDKit and create canonical/isomeric identity fields.

    Original SMILES is preserved untouched.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
    except ImportError as exc:
        raise ImportError(
            "RDKit is not installed in the active environment."
        ) from exc

    out = df.copy()

    statuses = []
    canon_isomeric = []
    canon_connectivity = []
    rdkit_formula = []
    errors = []

    for value in out[smiles_col]:
        smiles = _clean_text(value)

        if not smiles:
            statuses.append("MISSING")
            canon_isomeric.append("")
            canon_connectivity.append("")
            rdkit_formula.append("")
            errors.append("SMILES missing or blank")
            continue

        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                statuses.append("INVALID")
                canon_isomeric.append("")
                canon_connectivity.append("")
                rdkit_formula.append("")
                errors.append("RDKit MolFromSmiles returned None")
                continue

            statuses.append("VALID")

            canon_isomeric.append(
                Chem.MolToSmiles(
                    mol,
                    canonical=True,
                    isomericSmiles=True,
                )
            )

            # Connectivity-only representation intentionally removes stereochemistry.
            canon_connectivity.append(
                Chem.MolToSmiles(
                    mol,
                    canonical=True,
                    isomericSmiles=False,
                )
            )

            rdkit_formula.append(
                rdMolDescriptors.CalcMolFormula(mol)
            )
            errors.append("")

        except Exception as exc:
            statuses.append("INVALID")
            canon_isomeric.append("")
            canon_connectivity.append("")
            rdkit_formula.append("")
            errors.append(str(exc))

    out["SMILES_Parse_Status"] = statuses
    out["RDKit_Canonical_Isomeric_SMILES"] = canon_isomeric
    out["RDKit_Canonical_Connectivity_SMILES"] = canon_connectivity
    out["RDKit_Molecular_Formula"] = rdkit_formula
    out["SMILES_Parse_Error"] = errors

    return out


def add_identity_qc_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["Normalized_Preferred_Name"] = (
        out["Preferred Compound Name"]
        .map(normalize_name)
    )

    out["CAS_Clean"] = (
        out["CAS Number"]
        .map(_clean_text)
    )

    out["CAS_Present"] = out["CAS_Clean"].ne("")
    out["CAS_Format_Valid"] = out["CAS_Clean"].map(
        lambda x: validate_cas_format(x) if x else False
    )

    out["Formula_Clean"] = (
        out["Molecular Formula"]
        .map(_clean_text)
    )

    out["Formula_vs_RDKit"] = np.where(
        out["SMILES_Parse_Status"].eq("VALID")
        & out["Formula_Clean"].ne(""),
        np.where(
            out["Formula_Clean"].eq(out["RDKit_Molecular_Formula"]),
            "MATCH",
            "MISMATCH",
        ),
        "NOT_CHECKED",
    )

    return out


def _attach_group_size(
    df: pd.DataFrame,
    key: str,
    output_col: str,
    ignore_blank: bool = True,
) -> pd.DataFrame:
    out = df.copy()

    valid_key = out[key].astype(str)
    if ignore_blank:
        mask = valid_key.str.strip().ne("")
    else:
        mask = pd.Series(True, index=out.index)

    counts = (
        out.loc[mask]
        .groupby(key, dropna=False)[key]
        .transform("size")
    )

    out[output_col] = 1
    out.loc[mask, output_col] = counts.astype(int)

    return out


def detect_identity_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add duplicate-group sizes and coarse machine classifications.

    These classifications are screening labels only. They do not automatically
    change molecular identity.
    """
    out = df.copy()

    for key, col in [
        ("CAS_Clean", "CAS_Group_Size"),
        ("RDKit_Canonical_Isomeric_SMILES", "Isomeric_Structure_Group_Size"),
        ("RDKit_Canonical_Connectivity_SMILES", "Connectivity_Group_Size"),
        ("Normalized_Preferred_Name", "Normalized_Name_Group_Size"),
    ]:
        out = _attach_group_size(out, key, col)

    categories = []

    for _, row in out.iterrows():
        cas_dup = int(row["CAS_Group_Size"]) > 1 and bool(row["CAS_Clean"])
        iso_dup = (
            int(row["Isomeric_Structure_Group_Size"]) > 1
            and bool(row["RDKit_Canonical_Isomeric_SMILES"])
        )
        conn_dup = (
            int(row["Connectivity_Group_Size"]) > 1
            and bool(row["RDKit_Canonical_Connectivity_SMILES"])
        )
        name_dup = (
            int(row["Normalized_Name_Group_Size"]) > 1
            and bool(row["Normalized_Preferred_Name"])
        )

        if row["SMILES_Parse_Status"] != "VALID":
            category = "REVIEW_SMILES"

        elif cas_dup and iso_dup:
            category = "HIGH_CONFIDENCE_DUPLICATE_CANDIDATE"

        elif cas_dup and not iso_dup:
            category = "REVIEW_SAME_CAS_DIFFERENT_STRUCTURE"

        elif iso_dup and not cas_dup:
            category = "REVIEW_SAME_STRUCTURE_DIFFERENT_CAS"

        elif conn_dup and not iso_dup:
            category = "REVIEW_STEREOCHEMISTRY_OR_ISOMERISM"

        elif name_dup:
            category = "REVIEW_DUPLICATE_NORMALIZED_NAME"

        elif row["Formula_vs_RDKit"] == "MISMATCH":
            category = "REVIEW_FORMULA_SMILES_MISMATCH"

        elif row["CAS_Present"] and not row["CAS_Format_Valid"]:
            category = "REVIEW_CAS_FORMAT"

        elif not row["CAS_Present"]:
            category = "REVIEW_MISSING_CAS"

        else:
            category = "PASS_IDENTITY_SCREEN"

        categories.append(category)

    out["Identity_Screen_Category"] = categories

    return out


def make_group_table(
    df: pd.DataFrame,
    key: str,
    min_group_size: int = 2,
) -> pd.DataFrame:
    """
    Return all rows belonging to duplicated nonblank values of `key`.
    """
    work = df.copy()
    mask_nonblank = work[key].astype(str).str.strip().ne("")

    counts = (
        work.loc[mask_nonblank]
        .groupby(key, dropna=False)["Legacy_Compound_ID"]
        .transform("size")
    )

    selected = work.loc[mask_nonblank].copy()
    selected["_Group_Size"] = counts.astype(int)
    selected = selected[
        selected["_Group_Size"] >= min_group_size
    ].copy()

    if selected.empty:
        return selected

    selected = selected.sort_values(
        [key, "Legacy_Compound_ID"]
    ).reset_index(drop=True)

    return selected


def build_same_cas_different_structure(df: pd.DataFrame) -> pd.DataFrame:
    dup_cas = make_group_table(df, "CAS_Clean")
    if dup_cas.empty:
        return dup_cas

    group_n_structures = (
        dup_cas.groupby("CAS_Clean")[
            "RDKit_Canonical_Isomeric_SMILES"
        ]
        .nunique(dropna=True)
    )

    bad_cas = group_n_structures[
        group_n_structures > 1
    ].index

    return (
        dup_cas[
            dup_cas["CAS_Clean"].isin(bad_cas)
        ]
        .copy()
        .reset_index(drop=True)
    )


def build_same_structure_different_cas(df: pd.DataFrame) -> pd.DataFrame:
    dup_struct = make_group_table(
        df,
        "RDKit_Canonical_Isomeric_SMILES"
    )
    if dup_struct.empty:
        return dup_struct

    group_n_cas = (
        dup_struct.groupby(
            "RDKit_Canonical_Isomeric_SMILES"
        )["CAS_Clean"]
        .nunique(dropna=True)
    )

    bad_structures = group_n_cas[
        group_n_cas > 1
    ].index

    return (
        dup_struct[
            dup_struct[
                "RDKit_Canonical_Isomeric_SMILES"
            ].isin(bad_structures)
        ]
        .copy()
        .reset_index(drop=True)
    )


def build_property_conflict_audit(
    df: pd.DataFrame,
    duplicate_key: str = "RDKit_Canonical_Isomeric_SMILES",
    tolerance: float = 1e-9,
) -> pd.DataFrame:
    """
    For duplicated molecular identities, report static property fields that are
    not numerically identical.

    This is an audit only; no property value is selected automatically here.
    """
    duplicated = make_group_table(df, duplicate_key)
    if duplicated.empty:
        return pd.DataFrame(
            columns=[
                duplicate_key,
                "Property",
                "Distinct_Nonmissing_Values",
                "Values",
                "Legacy_Compound_IDs",
            ]
        )

    rows = []

    for identity_value, group in duplicated.groupby(duplicate_key):
        for prop in PROPERTY_COLUMNS:
            series = pd.to_numeric(
                group[prop],
                errors="coerce"
            ).dropna()

            if series.empty:
                continue

            rounded = series.round(10)
            unique_vals = sorted(rounded.unique().tolist())

            if len(unique_vals) > 1:
                rows.append({
                    duplicate_key: identity_value,
                    "Property": prop,
                    "Distinct_Nonmissing_Values": len(unique_vals),
                    "Values": " | ".join(map(str, unique_vals)),
                    "Legacy_Compound_IDs": " | ".join(
                        group["Legacy_Compound_ID"].astype(str)
                    ),
                })

    return pd.DataFrame(rows)


def build_review_candidates(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[
            df["Identity_Screen_Category"]
            != "PASS_IDENTITY_SCREEN"
        ]
        .copy()
        .sort_values(
            [
                "Identity_Screen_Category",
                "Legacy_Compound_ID",
            ]
        )
        .reset_index(drop=True)
    )


def build_correction_rules_template(
    review_candidates: pd.DataFrame,
) -> pd.DataFrame:
    """
    Human-reviewed correction layer.

    User/analyst fills only the rows that need an explicit change.
    No correction is applied in Part 1.
    """
    cols = [
        "Legacy_Compound_ID",
        "Preferred Compound Name",
        "CAS Number",
        "Canonical SMILES",
        "Identity_Screen_Category",
    ]

    template = review_candidates[cols].copy()

    template["Reviewed_Action"] = ""
    template["Final_Compound_ID"] = ""
    template["Corrected_Preferred_Name"] = ""
    template["Corrected_CAS"] = ""
    template["Corrected_SMILES"] = ""
    template["Alias_to_Add"] = ""
    template["Correction_Reason"] = ""
    template["Verification_Source"] = ""
    template["Review_Status"] = "PENDING"

    return template


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    def n(condition):
        return int(condition.sum())

    metrics = [
        ("Original curated rows", len(df)),
        ("Valid RDKit SMILES", n(df["SMILES_Parse_Status"].eq("VALID"))),
        ("Invalid RDKit SMILES", n(df["SMILES_Parse_Status"].eq("INVALID"))),
        ("Missing SMILES", n(df["SMILES_Parse_Status"].eq("MISSING"))),
        ("CAS present", n(df["CAS_Present"])),
        ("CAS missing", n(~df["CAS_Present"])),
        (
            "CAS present but format/check digit invalid",
            n(df["CAS_Present"] & ~df["CAS_Format_Valid"]),
        ),
        (
            "Formula vs RDKit mismatch",
            n(df["Formula_vs_RDKit"].eq("MISMATCH")),
        ),
        (
            "Rows in duplicate CAS groups",
            n(df["CAS_Group_Size"].gt(1) & df["CAS_Clean"].ne("")),
        ),
        (
            "Rows in duplicate isomeric-structure groups",
            n(
                df["Isomeric_Structure_Group_Size"].gt(1)
                & df["RDKit_Canonical_Isomeric_SMILES"].ne("")
            ),
        ),
        (
            "Rows in duplicate connectivity groups",
            n(
                df["Connectivity_Group_Size"].gt(1)
                & df["RDKit_Canonical_Connectivity_SMILES"].ne("")
            ),
        ),
        (
            "High-confidence duplicate candidate rows",
            n(
                df["Identity_Screen_Category"].eq(
                    "HIGH_CONFIDENCE_DUPLICATE_CANDIDATE"
                )
            ),
        ),
        (
            "Total rows requiring identity review",
            n(
                ~df["Identity_Screen_Category"].eq(
                    "PASS_IDENTITY_SCREEN"
                )
            ),
        ),
    ]

    return pd.DataFrame(metrics, columns=["Metric", "Value"])


def export_part1_audits(
    scanned_master: pd.DataFrame,
    audit_dir: Path | str,
) -> dict[str, Path]:
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    duplicate_cas = make_group_table(
        scanned_master,
        "CAS_Clean"
    )
    duplicate_isomeric = make_group_table(
        scanned_master,
        "RDKit_Canonical_Isomeric_SMILES"
    )
    duplicate_connectivity = make_group_table(
        scanned_master,
        "RDKit_Canonical_Connectivity_SMILES"
    )

    same_cas_diff_structure = build_same_cas_different_structure(
        scanned_master
    )
    same_structure_diff_cas = build_same_structure_different_cas(
        scanned_master
    )

    review = build_review_candidates(
        scanned_master
    )

    rules = build_correction_rules_template(
        review
    )

    property_conflicts = build_property_conflict_audit(
        scanned_master
    )

    missing_identity = scanned_master[
        scanned_master["CAS_Clean"].eq("")
        | scanned_master["Canonical SMILES"].map(_clean_text).eq("")
        | scanned_master["Preferred Compound Name"].map(_clean_text).eq("")
    ].copy()

    summary = build_summary(
        scanned_master
    )

    outputs = {
        "identity_scan": audit_dir / "00_master_identity_scan.csv",
        "duplicate_cas": audit_dir / "00_duplicate_cas_groups.csv",
        "duplicate_isomeric_structure": audit_dir / "00_duplicate_isomeric_structure_groups.csv",
        "duplicate_connectivity": audit_dir / "00_duplicate_connectivity_groups.csv",
        "same_cas_different_structure": audit_dir / "00_same_cas_different_structure.csv",
        "same_structure_different_cas": audit_dir / "00_same_structure_different_cas.csv",
        "missing_identity": audit_dir / "00_missing_identity_fields.csv",
        "property_conflicts": audit_dir / "00_duplicate_identity_property_conflicts.csv",
        "review_candidates": audit_dir / "00_identity_review_candidates.csv",
        "rules_template": audit_dir / "00_identity_correction_rules_template.csv",
        "summary": audit_dir / "00_identity_scan_summary.csv",
    }

    scanned_master.to_csv(
        outputs["identity_scan"],
        index=False
    )
    duplicate_cas.to_csv(
        outputs["duplicate_cas"],
        index=False
    )
    duplicate_isomeric.to_csv(
        outputs["duplicate_isomeric_structure"],
        index=False
    )
    duplicate_connectivity.to_csv(
        outputs["duplicate_connectivity"],
        index=False
    )
    same_cas_diff_structure.to_csv(
        outputs["same_cas_different_structure"],
        index=False
    )
    same_structure_diff_cas.to_csv(
        outputs["same_structure_different_cas"],
        index=False
    )
    missing_identity.to_csv(
        outputs["missing_identity"],
        index=False
    )
    property_conflicts.to_csv(
        outputs["property_conflicts"],
        index=False
    )
    review.to_csv(
        outputs["review_candidates"],
        index=False
    )
    rules.to_csv(
        outputs["rules_template"],
        index=False
    )
    summary.to_csv(
        outputs["summary"],
        index=False
    )

    return outputs



def _split_pipe_values(value):
    """
    Split values previously collapsed into a single cell using '|'.

    Used only for auditing older unique-by-name / curated sheets.
    """
    text = _clean_text(value)
    if not text:
        return []

    return [
        part.strip()
        for part in text.split("|")
        if part.strip()
    ]


def _canonicalize_smiles_value(smiles_value):
    """
    Return RDKit isomeric + connectivity canonical SMILES for one SMILES token.
    """
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError(
            "RDKit is not installed in the active environment."
        ) from exc

    smiles = _clean_text(smiles_value)
    if not smiles:
        return "", "", "MISSING"

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "", "", "INVALID"

        isomeric = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )
        connectivity = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=False,
        )
        return isomeric, connectivity, "VALID"

    except Exception:
        return "", "", "INVALID"


def load_all_1517_compounds(
    workbook_path,
    sheet_name="All_1517_Compounds",
    expected_rows=1517,
):
    """
    Load the historical unique-by-name table used before Merged_Compounds_Final.

    This sheet is used only as provenance for auditing possible over-merges.
    """
    workbook_path = Path(workbook_path)

    df = pd.read_excel(
        workbook_path,
        sheet_name=sheet_name,
    )

    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows in {sheet_name}, found {len(df)}."
        )

    required = [
        "#",
        "Compound Name",
        "Molecular Formula",
        "CAS Number",
        "Canonical SMILES",
        "Rows in Master Sheet",
        "QC Note",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"{sheet_name} missing required columns: "
            + ", ".join(missing)
        )

    return df.copy()


def build_all1517_identity_conflict_audit(all1517_df):
    """
    Detect rows in the historical unique-by-name table where one name had more
    than one CAS, SMILES, formula, or RDKit-resolved structure encoded in a cell.

    This catches possible OVER-MERGING that cannot be detected by scanning only
    the final 1,282-row master.
    """
    records = []

    for _, row in all1517_df.iterrows():
        cas_values = _split_pipe_values(row.get("CAS Number"))
        smiles_values = _split_pipe_values(row.get("Canonical SMILES"))
        formula_values = _split_pipe_values(row.get("Molecular Formula"))

        iso_structures = []
        conn_structures = []
        invalid_smiles = []

        for smiles in smiles_values:
            iso, conn, status = _canonicalize_smiles_value(smiles)
            if status == "VALID":
                iso_structures.append(iso)
                conn_structures.append(conn)
            elif smiles:
                invalid_smiles.append(smiles)

        unique_cas = sorted(set(cas_values))
        unique_smiles = sorted(set(smiles_values))
        unique_formula = sorted(set(formula_values))
        unique_iso = sorted(set(iso_structures))
        unique_conn = sorted(set(conn_structures))

        has_conflict = (
            len(unique_cas) > 1
            or len(unique_formula) > 1
            or len(unique_iso) > 1
            or len(unique_conn) > 1
            or bool(invalid_smiles)
        )

        if not has_conflict:
            continue

        if len(unique_cas) > 1 and len(unique_conn) > 1:
            category = "MULTIPLE_CAS_AND_CONNECTIVITY"
        elif len(unique_conn) > 1:
            category = "MULTIPLE_CONNECTIVITY"
        elif len(unique_iso) > 1:
            category = "MULTIPLE_STEREOCHEMISTRY"
        elif len(unique_cas) > 1:
            category = "MULTIPLE_CAS_SAME_STRUCTURE_OR_UNKNOWN"
        elif len(unique_formula) > 1:
            category = "MULTIPLE_FORMULA"
        else:
            category = "INVALID_SMILES_TOKEN"

        records.append({
            "All1517_Row_ID": row["#"],
            "Compound_Name": row["Compound Name"],
            "Rows_in_Master_Sheet": row["Rows in Master Sheet"],
            "QC_Note": row["QC Note"],
            "Conflict_Category": category,
            "CAS_Value_Count": len(unique_cas),
            "CAS_Values": " | ".join(unique_cas),
            "Raw_SMILES_Value_Count": len(unique_smiles),
            "Raw_SMILES_Values": " | ".join(unique_smiles),
            "RDKit_Isomeric_Structure_Count": len(unique_iso),
            "RDKit_Isomeric_Structures": " | ".join(unique_iso),
            "RDKit_Connectivity_Count": len(unique_conn),
            "RDKit_Connectivity_Structures": " | ".join(unique_conn),
            "Formula_Value_Count": len(unique_formula),
            "Formula_Values": " | ".join(unique_formula),
            "Invalid_SMILES_Tokens": " | ".join(invalid_smiles),
        })

    return pd.DataFrame(records)


def _parse_original_row_ids(value):
    text = _clean_text(value)
    if not text:
        return []

    ids = []

    for token in text.split(","):
        token = token.strip()

        try:
            ids.append(int(float(token)))
        except (TypeError, ValueError):
            continue

    return ids


def build_merged_master_overmerge_audit(
    merged_master,
    all1517_df,
):
    """
    Reconstruct each final merged compound from the historical All_1517 rows and
    flag groups whose source rows contain conflicting CAS / molecular structure.

    IMPORTANT:
    - Multiple text SMILES that RDKit canonicalizes to one structure are not treated
      as a structural conflict.
    - Same CAS + equivalent structures remains a valid merge candidate.
    - Different CAS and/or genuinely different connectivity is sent for review.
    """
    source_lookup = {
        int(row["#"]): row
        for _, row in all1517_df.iterrows()
        if pd.notna(row["#"])
    }

    records = []

    for _, merged_row in merged_master.iterrows():
        source_ids = _parse_original_row_ids(
            merged_row.get("Original # Values")
        )

        if not source_ids:
            continue

        source_rows = [
            source_lookup[source_id]
            for source_id in source_ids
            if source_id in source_lookup
        ]

        cas_values = []
        formula_values = []
        raw_smiles_values = []
        iso_structures = []
        conn_structures = []
        source_names = []

        for source in source_rows:
            source_names.append(
                _clean_text(source.get("Compound Name"))
            )

            cas_values.extend(
                _split_pipe_values(source.get("CAS Number"))
            )
            formula_values.extend(
                _split_pipe_values(source.get("Molecular Formula"))
            )

            for smiles in _split_pipe_values(
                source.get("Canonical SMILES")
            ):
                raw_smiles_values.append(smiles)
                iso, conn, status = _canonicalize_smiles_value(smiles)

                if status == "VALID":
                    iso_structures.append(iso)
                    conn_structures.append(conn)

        unique_cas = sorted(set(cas_values))
        unique_formula = sorted(set(formula_values))
        unique_iso = sorted(set(iso_structures))
        unique_conn = sorted(set(conn_structures))

        # Same CAS and one resolved connectivity is generally a safe merge;
        # anything broader deserves review.
        needs_review = (
            len(unique_cas) > 1
            or len(unique_conn) > 1
            or len(unique_formula) > 1
        )

        if not needs_review:
            continue

        if len(unique_cas) > 1 and len(unique_conn) > 1:
            category = "POSSIBLE_OVERMERGE_MULTI_CAS_MULTI_STRUCTURE"
        elif len(unique_conn) > 1:
            category = "POSSIBLE_OVERMERGE_MULTI_STRUCTURE"
        elif len(unique_cas) > 1:
            category = "REVIEW_MULTI_CAS"
        else:
            category = "REVIEW_MULTI_FORMULA"

        records.append({
            "Legacy_Compound_ID": merged_row.get("Legacy_Compound_ID", ""),
            "Preferred_Compound_Name": merged_row.get(
                "Preferred Compound Name", ""
            ),
            "Final_CAS_Current": merged_row.get("CAS Number", ""),
            "Final_SMILES_Current": merged_row.get(
                "Canonical SMILES", ""
            ),
            "Original_1517_Row_IDs": ", ".join(
                map(str, source_ids)
            ),
            "Original_Names": " | ".join(
                sorted(set(source_names))
            ),
            "Review_Category": category,
            "Source_CAS_Count": len(unique_cas),
            "Source_CAS_Values": " | ".join(unique_cas),
            "Source_Formula_Count": len(unique_formula),
            "Source_Formula_Values": " | ".join(unique_formula),
            "Source_RDKit_Isomeric_Count": len(unique_iso),
            "Source_RDKit_Isomeric_Structures": " | ".join(unique_iso),
            "Source_RDKit_Connectivity_Count": len(unique_conn),
            "Source_RDKit_Connectivity_Structures": " | ".join(unique_conn),
            "Identity_SMILES_Note": merged_row.get(
                "Identity / SMILES Note", ""
            ),
            "Original_QC_Notes": merged_row.get(
                "Original QC Notes", ""
            ),
        })

    return pd.DataFrame(records)


def load_raw_measurement_identity_columns(
    workbook_path,
    sheet_name="Master_Dataset",
):
    """
    Load only the raw identity columns required for the over-merge audit.
    """
    workbook_path = Path(workbook_path)

    df = pd.read_excel(
        workbook_path,
        sheet_name=sheet_name,
    )

    required = [
        "Compound Name",
        "Formula",
        "CAS Number",
        "Canonical SMILES",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"{sheet_name} missing required identity columns: "
            + ", ".join(missing)
        )

    keep = [
        c for c in [
            "Record Id",
            "Compound Name",
            "Formula",
            "CAS Number",
            "Canonical SMILES",
            "Temperature K",
            "Viscosity mPa.s",
        ]
        if c in df.columns
    ]

    return df[keep].copy()


def build_raw_measurement_name_identity_conflicts(
    measurements,
):
    """
    Find raw measurement names associated with multiple CAS / structures.

    This audit uses the original measurement master as evidence only. Raw CAS and
    raw SMILES are NOT automatically treated as authoritative.
    """
    work = measurements.copy()

    work["Name_Normalized_Audit"] = (
        work["Compound Name"]
        .map(normalize_name)
    )

    records = []

    for name_key, group in work.groupby(
        "Name_Normalized_Audit",
        dropna=False,
    ):
        if not name_key:
            continue

        display_names = sorted(
            set(
                _clean_text(v)
                for v in group["Compound Name"]
                if _clean_text(v)
            )
        )

        cas_values = sorted(
            set(
                _clean_text(v)
                for v in group["CAS Number"]
                if _clean_text(v)
            )
        )

        formula_values = sorted(
            set(
                _clean_text(v)
                for v in group["Formula"]
                if _clean_text(v)
            )
        )

        raw_smiles = sorted(
            set(
                _clean_text(v)
                for v in group["Canonical SMILES"]
                if _clean_text(v)
            )
        )

        iso_structures = []
        conn_structures = []

        for smiles in raw_smiles:
            iso, conn, status = _canonicalize_smiles_value(
                smiles
            )
            if status == "VALID":
                iso_structures.append(iso)
                conn_structures.append(conn)

        unique_iso = sorted(set(iso_structures))
        unique_conn = sorted(set(conn_structures))

        if (
            len(cas_values) <= 1
            and len(formula_values) <= 1
            and len(unique_iso) <= 1
            and len(unique_conn) <= 1
        ):
            continue

        if len(cas_values) > 1 and len(unique_conn) > 1:
            category = "RAW_NAME_MULTI_CAS_MULTI_STRUCTURE"
        elif len(unique_conn) > 1:
            category = "RAW_NAME_MULTI_STRUCTURE"
        elif len(unique_iso) > 1:
            category = "RAW_NAME_MULTI_STEREO"
        elif len(cas_values) > 1:
            category = "RAW_NAME_MULTI_CAS"
        else:
            category = "RAW_NAME_MULTI_FORMULA"

        records.append({
            "Name_Normalized": name_key,
            "Displayed_Names": " | ".join(display_names),
            "Measurement_Row_Count": len(group),
            "Conflict_Category": category,
            "CAS_Count": len(cas_values),
            "CAS_Values": " | ".join(cas_values),
            "Formula_Count": len(formula_values),
            "Formula_Values": " | ".join(formula_values),
            "Raw_SMILES_Count": len(raw_smiles),
            "Raw_SMILES_Values": " | ".join(raw_smiles),
            "RDKit_Isomeric_Count": len(unique_iso),
            "RDKit_Isomeric_Structures": " | ".join(unique_iso),
            "RDKit_Connectivity_Count": len(unique_conn),
            "RDKit_Connectivity_Structures": " | ".join(unique_conn),
        })

    return pd.DataFrame(records)


def export_part1b_overmerge_audits(
    merged_master,
    all1517_df,
    measurements,
    audit_dir,
):
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    all1517_conflicts = build_all1517_identity_conflict_audit(
        all1517_df
    )

    merged_overmerge = build_merged_master_overmerge_audit(
        merged_master,
        all1517_df,
    )

    measurement_conflicts = (
        build_raw_measurement_name_identity_conflicts(
            measurements
        )
    )

    outputs = {
        "all1517_conflicts":
            audit_dir / "00_all1517_identity_conflicts.csv",
        "merged_overmerge_candidates":
            audit_dir / "00_merged_master_overmerge_candidates.csv",
        "raw_measurement_name_conflicts":
            audit_dir / "00_raw_measurement_name_identity_conflicts.csv",
        "part1b_summary":
            audit_dir / "00_part1b_overmerge_summary.csv",
    }

    summary = pd.DataFrame([
        {
            "Metric": "All_1517 rows with multi-value identity conflicts",
            "Value": len(all1517_conflicts),
        },
        {
            "Metric": "Merged-master rows requiring over-merge review",
            "Value": len(merged_overmerge),
        },
        {
            "Metric": "Raw measurement names with >1 CAS/formula/structure",
            "Value": len(measurement_conflicts),
        },
    ])

    all1517_conflicts.to_csv(
        outputs["all1517_conflicts"],
        index=False,
    )

    merged_overmerge.to_csv(
        outputs["merged_overmerge_candidates"],
        index=False,
    )

    measurement_conflicts.to_csv(
        outputs["raw_measurement_name_conflicts"],
        index=False,
    )

    summary.to_csv(
        outputs["part1b_summary"],
        index=False,
    )

    return outputs, summary



IDENTITY_ACTION_COLUMNS = [
    "Legacy_Compound_ID",
    "Action",
    "Merge_Into_ID",
    "Corrected_Preferred_Name",
    "Corrected_CAS",
    "Corrected_SMILES",
    "Alias_to_Add",
    "Decision_Reason",
    "Verification_Source",
    "Finalization_Blocker",
]


def load_identity_actions(actions_path):
    actions_path = Path(actions_path)
    if not actions_path.exists():
        raise FileNotFoundError(
            f"Identity actions file not found: {actions_path}"
        )

    actions = pd.read_csv(actions_path, dtype=str).fillna("")

    missing = [
        c for c in IDENTITY_ACTION_COLUMNS
        if c not in actions.columns
    ]
    if missing:
        raise KeyError(
            "Identity action file missing columns: "
            + ", ".join(missing)
        )

    allowed = {
        "KEEP",
        "CORRECT_FIELDS",
        "MERGE_INTO",
        "KEEP_BLOCKED_REVIEW",
    }

    bad_actions = sorted(
        set(actions["Action"]) - allowed
    )
    if bad_actions:
        raise ValueError(
            "Unsupported identity actions: "
            + ", ".join(bad_actions)
        )

    if actions["Legacy_Compound_ID"].duplicated().any():
        dups = actions.loc[
            actions["Legacy_Compound_ID"].duplicated(keep=False),
            "Legacy_Compound_ID",
        ].tolist()
        raise ValueError(
            "Duplicate action rows for Legacy_Compound_ID: "
            + ", ".join(dups)
        )

    return actions


def _append_semicolon_values(*values):
    tokens = []
    seen = set()

    for value in values:
        text = _clean_text(value)
        if not text:
            continue

        for token in re.split(r"\s*;\s*", text):
            token = token.strip()
            if not token:
                continue

            key = token.casefold()
            if key not in seen:
                seen.add(key)
                tokens.append(token)

    return "; ".join(tokens)


def _union_original_numbers(values):
    nums = []
    seen = set()

    for value in values:
        text = _clean_text(value)
        if not text:
            continue

        for token in re.split(r"\s*,\s*", text):
            token = token.strip()
            if not token:
                continue

            if token not in seen:
                seen.add(token)
                nums.append(token)

    def sort_key(x):
        try:
            return (0, int(float(x)))
        except Exception:
            return (1, x)

    return ", ".join(sorted(nums, key=sort_key))


def apply_identity_actions(
    master_scan,
    actions,
):
    """
    Apply only reviewed identity actions.

    Output includes all original rows, including rows retired by a merge.
    No raw source workbook is modified.
    """
    out = master_scan.copy()

    out["Final_Compound_ID"] = out["Legacy_Compound_ID"]
    out["Identity_Action"] = "KEEP"
    out["Merge_Into_ID"] = ""
    out["Identity_Correction_Reason"] = ""
    out["Identity_Verification_Source"] = ""
    out["Finalization_Blocker"] = ""
    out["Record_Status"] = "ACTIVE"

    action_lookup = (
        actions.set_index("Legacy_Compound_ID")
        .to_dict(orient="index")
    )

    missing_action_ids = sorted(
        set(action_lookup) - set(out["Legacy_Compound_ID"])
    )
    if missing_action_ids:
        raise ValueError(
            "Action file contains IDs not present in master: "
            + ", ".join(missing_action_ids)
        )

    for idx, row in out.iterrows():
        legacy_id = row["Legacy_Compound_ID"]

        if legacy_id not in action_lookup:
            continue

        action = action_lookup[legacy_id]
        action_name = action["Action"]

        out.at[idx, "Identity_Action"] = action_name
        out.at[idx, "Identity_Correction_Reason"] = (
            action["Decision_Reason"]
        )
        out.at[idx, "Identity_Verification_Source"] = (
            action["Verification_Source"]
        )
        out.at[idx, "Finalization_Blocker"] = (
            action["Finalization_Blocker"]
        )

        if action_name == "MERGE_INTO":
            target = action["Merge_Into_ID"].strip()

            if not target:
                raise ValueError(
                    f"{legacy_id} is MERGE_INTO but target is blank."
                )

            out.at[idx, "Final_Compound_ID"] = target
            out.at[idx, "Merge_Into_ID"] = target
            out.at[idx, "Record_Status"] = "RETIRED_MERGED"

        else:
            # Field corrections apply only to active identities.
            if action["Corrected_Preferred_Name"].strip():
                out.at[
                    idx,
                    "Preferred Compound Name",
                ] = action["Corrected_Preferred_Name"].strip()

            if action["Corrected_CAS"].strip():
                out.at[
                    idx,
                    "CAS Number",
                ] = action["Corrected_CAS"].strip()

            if action["Corrected_SMILES"].strip():
                out.at[
                    idx,
                    "Canonical SMILES",
                ] = action["Corrected_SMILES"].strip()

            if action_name == "KEEP_BLOCKED_REVIEW":
                out.at[idx, "Record_Status"] = "ACTIVE_BLOCKED_REVIEW"

    return out


def build_provisional_corrected_master(
    action_applied_rows,
    actions,
):
    """
    Collapse reviewed MERGE_INTO rows into their survivor identity while preserving
    provenance.

    Property policy in Part 2A:
    - survivor row remains authoritative when it has a nonmissing property;
    - a retired row may fill a missing survivor property;
    - conflicting nonmissing property values are NOT silently averaged;
    - such conflicts are reported separately and remain Part-2B review items.
    """
    rows = action_applied_rows.copy()

    # Map every target back to an existing active row.
    active_ids = set(
        rows.loc[
            rows["Record_Status"].ne("RETIRED_MERGED"),
            "Legacy_Compound_ID",
        ]
    )

    merge_targets = set(
        rows.loc[
            rows["Record_Status"].eq("RETIRED_MERGED"),
            "Final_Compound_ID",
        ]
    )

    bad_targets = sorted(merge_targets - active_ids)
    if bad_targets:
        raise ValueError(
            "Merge target is not an active original identity: "
            + ", ".join(bad_targets)
        )

    action_lookup = (
        actions.set_index("Legacy_Compound_ID")
        .to_dict(orient="index")
    )

    final_rows = []
    property_conflicts = []

    for final_id, group in rows.groupby(
        "Final_Compound_ID",
        sort=False,
    ):
        survivor_rows = group[
            group["Legacy_Compound_ID"].eq(final_id)
        ]

        if survivor_rows.empty:
            raise ValueError(
                f"No survivor row found for Final_Compound_ID={final_id}"
            )

        base = survivor_rows.iloc[0].copy()

        retired = group[
            group["Record_Status"].eq("RETIRED_MERGED")
        ]

        # Total measurement-row coverage.
        numeric_counts = pd.to_numeric(
            group["Total Rows in Master Sheet"],
            errors="coerce",
        ).dropna()

        if not numeric_counts.empty:
            base["Total Rows in Master Sheet"] = int(
                numeric_counts.sum()
            )

        original_name_counts = pd.to_numeric(
            group["Original Name Rows Merged"],
            errors="coerce",
        ).dropna()

        if not original_name_counts.empty:
            base["Original Name Rows Merged"] = int(
                original_name_counts.sum()
            )

        base["Original # Values"] = _union_original_numbers(
            group["Original # Values"].tolist()
        )

        aliases = [
            base.get("Synonyms / Alternate Names", "")
        ]

        for _, g_row in group.iterrows():
            if g_row["Legacy_Compound_ID"] != final_id:
                aliases.append(
                    g_row.get("Preferred Compound Name", "")
                )
                aliases.append(
                    g_row.get("Synonyms / Alternate Names", "")
                )

            action = action_lookup.get(
                g_row["Legacy_Compound_ID"],
                {},
            )
            aliases.append(
                action.get("Alias_to_Add", "")
            )

        base["Synonyms / Alternate Names"] = (
            _append_semicolon_values(*aliases)
        )

        base["Identity / SMILES Note"] = _append_semicolon_values(
            base.get("Identity / SMILES Note", ""),
            "Part 2A identity correction applied",
            "Merged legacy IDs: "
            + ", ".join(
                retired["Legacy_Compound_ID"].astype(str)
            )
            if not retired.empty
            else "",
        )

        base["Source / Verification Notes"] = _append_semicolon_values(
            *group["Source / Verification Notes"].tolist(),
            *group["Identity_Verification_Source"].tolist(),
        )

        # Fill survivor missing properties from merge partners only.
        for prop in PROPERTY_COLUMNS:
            survivor_value = pd.to_numeric(
                pd.Series([base.get(prop)]),
                errors="coerce",
            ).iloc[0]

            partner_values = pd.to_numeric(
                retired[prop],
                errors="coerce",
            ).dropna()

            if pd.isna(survivor_value) and not partner_values.empty:
                base[prop] = partner_values.iloc[0]

            all_values = pd.to_numeric(
                group[prop],
                errors="coerce",
            ).dropna()

            unique_values = sorted(
                set(all_values.round(10).tolist())
            )

            if len(unique_values) > 1:
                property_conflicts.append({
                    "Final_Compound_ID": final_id,
                    "Preferred Compound Name": base[
                        "Preferred Compound Name"
                    ],
                    "Property": prop,
                    "Legacy_Compound_IDs": " | ".join(
                        group["Legacy_Compound_ID"].astype(str)
                    ),
                    "Values": " | ".join(
                        map(str, unique_values)
                    ),
                    "Part2A_Rule": (
                        "Survivor kept if nonmissing; "
                        "conflict requires Part 2B review."
                    ),
                })

        base["Legacy_Compound_ID"] = final_id
        base["Final_Compound_ID"] = final_id
        base["Record_Status"] = (
            "ACTIVE_BLOCKED_REVIEW"
            if group["Finalization_Blocker"]
            .astype(str)
            .str.strip()
            .ne("")
            .any()
            else "ACTIVE"
        )

        final_rows.append(base)

    provisional = pd.DataFrame(final_rows).reset_index(drop=True)
    conflicts = pd.DataFrame(property_conflicts)

    return provisional, conflicts


def revalidate_corrected_identity_master(
    provisional_master,
):
    """
    Re-run RDKit/CAS/formula identity checks on the provisional corrected master.
    """
    checked = add_rdkit_identity_columns(
        provisional_master,
        smiles_col="Canonical SMILES",
    )
    checked = add_identity_qc_columns(
        checked
    )
    checked = detect_identity_groups(
        checked
    )

    return checked


def build_part2a_validation_summary(
    corrected_master,
    property_conflicts,
):
    exact_structure_dups = make_group_table(
        corrected_master,
        "RDKit_Canonical_Isomeric_SMILES",
    )

    duplicate_cas = make_group_table(
        corrected_master,
        "CAS_Clean",
    )

    blockers = corrected_master[
        corrected_master["Finalization_Blocker"]
        .astype(str)
        .str.strip()
        .ne("")
    ]

    metrics = [
        ("Provisional corrected unique identities", len(corrected_master)),
        (
            "RDKit valid SMILES",
            int(
                corrected_master["SMILES_Parse_Status"]
                .eq("VALID")
                .sum()
            ),
        ),
        (
            "Invalid/missing SMILES",
            int(
                ~corrected_master["SMILES_Parse_Status"]
                .eq("VALID")
                .sum()
            ),
        ),
        (
            "Rows in duplicate CAS groups",
            len(duplicate_cas),
        ),
        (
            "Rows in duplicate exact isomeric-structure groups",
            len(exact_structure_dups),
        ),
        (
            "Property conflicts remaining after identity merges",
            len(property_conflicts),
        ),
        (
            "Finalization blocker rows",
            len(blockers),
        ),
    ]

    return pd.DataFrame(
        metrics,
        columns=["Metric", "Value"],
    )



def chen_hvap_at_nb_kjmol(
    Tb_K,
    Tc_K,
    Pc_MPa,
):
    """
    Chen correlation for enthalpy of vaporization at the normal boiling point.

    Inputs
    ------
    Tb_K : K
    Tc_K : K
    Pc_MPa : MPa

    Returns
    -------
    kJ/mol
    """
    import math

    R = 8.31446261815324  # J/mol/K

    Tb_K = float(Tb_K)
    Tc_K = float(Tc_K)
    Pc_bar = float(Pc_MPa) * 10.0

    Tr = Tb_K / Tc_K

    hvap_j_mol = (
        R
        * Tb_K
        * (
            3.978 * Tr
            - 3.958
            + 1.555 * math.log(Pc_bar)
        )
        / (1.07 - Tr)
    )

    return hvap_j_mol / 1000.0


def load_property_resolutions(
    resolution_path,
):
    resolution_path = Path(resolution_path)

    if not resolution_path.exists():
        raise FileNotFoundError(
            f"Property resolution file not found: {resolution_path}"
        )

    df = pd.read_csv(
        resolution_path,
        dtype=str,
    ).fillna("")

    required = [
        "Legacy_Compound_ID",
        "Tc_K",
        "Pc_MPa",
        "NBP_K",
        "DeltaHvap_NBP_kJmol",
        "Property_Status",
        "Property_Source_Method",
        "Resolution_Note",
        "Clear_Finalization_Blocker",
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise KeyError(
            "Property resolution file missing columns: "
            + ", ".join(missing)
        )

    return df


def _to_float_or_nan(value):
    text = _clean_text(value)

    if not text:
        return np.nan

    return float(text)


def apply_part2b_property_resolutions(
    provisional_master,
    resolutions,
):
    """
    Apply reviewed Part-2B property decisions.

    A blank numeric field in the resolution file explicitly means:
    clear/reset that property to NaN.

    Tr and Pr are recomputed from the final Tc/Pc/NBP values whenever possible.
    """
    out = provisional_master.copy()

    lookup = (
        resolutions.set_index("Legacy_Compound_ID")
        .to_dict(orient="index")
    )

    unknown = sorted(
        set(lookup)
        - set(out["Legacy_Compound_ID"])
    )

    if unknown:
        raise ValueError(
            "Property resolutions contain unknown IDs: "
            + ", ".join(unknown)
        )

    for idx, row in out.iterrows():
        cid = row["Legacy_Compound_ID"]

        if cid not in lookup:
            continue

        rule = lookup[cid]

        out.at[
            idx,
            "Critical Temperature, Tc (K)",
        ] = _to_float_or_nan(rule["Tc_K"])

        out.at[
            idx,
            "Critical Pressure, Pc (MPa)",
        ] = _to_float_or_nan(rule["Pc_MPa"])

        out.at[
            idx,
            "Normal Boiling Point, NBP (K)",
        ] = _to_float_or_nan(rule["NBP_K"])

        out.at[
            idx,
            "ΔHvap @ NBP (kJ/mol)",
        ] = _to_float_or_nan(
            rule["DeltaHvap_NBP_kJmol"]
        )

        out.at[
            idx,
            "Property Status",
        ] = rule["Property_Status"]

        out.at[
            idx,
            "Property Source / Method",
        ] = rule["Property_Source_Method"]

        out.at[
            idx,
            "Source / Verification Notes",
        ] = _append_semicolon_values(
            out.at[
                idx,
                "Source / Verification Notes",
            ],
            rule["Resolution_Note"],
        )

        tc = pd.to_numeric(
            pd.Series(
                [
                    out.at[
                        idx,
                        "Critical Temperature, Tc (K)",
                    ]
                ]
            ),
            errors="coerce",
        ).iloc[0]

        pc = pd.to_numeric(
            pd.Series(
                [
                    out.at[
                        idx,
                        "Critical Pressure, Pc (MPa)",
                    ]
                ]
            ),
            errors="coerce",
        ).iloc[0]

        tb = pd.to_numeric(
            pd.Series(
                [
                    out.at[
                        idx,
                        "Normal Boiling Point, NBP (K)",
                    ]
                ]
            ),
            errors="coerce",
        ).iloc[0]

        if pd.notna(tc) and pd.notna(tb):
            out.at[
                idx,
                "Reduced Temperature @ NBP, Tr",
            ] = float(tb) / float(tc)
        else:
            out.at[
                idx,
                "Reduced Temperature @ NBP, Tr",
            ] = np.nan

        if pd.notna(pc):
            out.at[
                idx,
                "Reduced Pressure @ NBP, Pr",
            ] = 0.101325 / float(pc)
        else:
            out.at[
                idx,
                "Reduced Pressure @ NBP, Pr",
            ] = np.nan

        if (
            rule["Clear_Finalization_Blocker"]
            .strip()
            .upper()
            == "YES"
        ):
            out.at[
                idx,
                "Finalization_Blocker",
            ] = ""

            if (
                out.at[idx, "Record_Status"]
                == "ACTIVE_BLOCKED_REVIEW"
            ):
                out.at[
                    idx,
                    "Record_Status",
                ] = "ACTIVE"

    return out


def build_part2b_summary(
    corrected_master,
):
    duplicate_cas = make_group_table(
        corrected_master,
        "CAS_Clean",
    )

    duplicate_iso = make_group_table(
        corrected_master,
        "RDKit_Canonical_Isomeric_SMILES",
    )

    blockers = corrected_master[
        corrected_master[
            "Finalization_Blocker"
        ]
        .astype(str)
        .str.strip()
        .ne("")
    ]

    valid_smiles = int(
        corrected_master[
            "SMILES_Parse_Status"
        ]
        .eq("VALID")
        .sum()
    )

    invalid_or_missing = int(
        (
            ~corrected_master[
                "SMILES_Parse_Status"
            ].eq("VALID")
        ).sum()
    )

    core_property_missing = int(
        corrected_master[
            [
                "Critical Temperature, Tc (K)",
                "Critical Pressure, Pc (MPa)",
                "Normal Boiling Point, NBP (K)",
                "ΔHvap @ NBP (kJ/mol)",
            ]
        ]
        .isna()
        .any(axis=1)
        .sum()
    )

    return pd.DataFrame(
        [
            (
                "Corrected unique identities",
                len(corrected_master),
            ),
            (
                "RDKit valid SMILES",
                valid_smiles,
            ),
            (
                "Invalid/missing SMILES",
                invalid_or_missing,
            ),
            (
                "Rows in duplicate CAS groups",
                len(duplicate_cas),
            ),
            (
                "Rows in duplicate exact isomeric-structure groups",
                len(duplicate_iso),
            ),
            (
                "Compounds missing >=1 core property",
                core_property_missing,
            ),
            (
                "Remaining finalization blockers",
                len(blockers),
            ),
        ],
        columns=[
            "Metric",
            "Value",
        ],
    )


def fix_part2a_validation_summary(
    corrected_master,
    property_conflicts,
):
    """
    Corrected version of the Part-2A summary helper.

    The earlier version had a display-only operator-precedence bug in the
    Invalid/missing SMILES metric. The underlying corrected master was unaffected.
    """
    exact_structure_dups = make_group_table(
        corrected_master,
        "RDKit_Canonical_Isomeric_SMILES",
    )

    duplicate_cas = make_group_table(
        corrected_master,
        "CAS_Clean",
    )

    blockers = corrected_master[
        corrected_master[
            "Finalization_Blocker"
        ]
        .astype(str)
        .str.strip()
        .ne("")
    ]

    valid = int(
        corrected_master[
            "SMILES_Parse_Status"
        ]
        .eq("VALID")
        .sum()
    )

    invalid_missing = int(
        (
            ~corrected_master[
                "SMILES_Parse_Status"
            ].eq("VALID")
        ).sum()
    )

    return pd.DataFrame(
        [
            (
                "Provisional corrected unique identities",
                len(corrected_master),
            ),
            (
                "RDKit valid SMILES",
                valid,
            ),
            (
                "Invalid/missing SMILES",
                invalid_missing,
            ),
            (
                "Rows in duplicate CAS groups",
                len(duplicate_cas),
            ),
            (
                "Rows in duplicate exact isomeric-structure groups",
                len(exact_structure_dups),
            ),
            (
                "Property conflicts remaining after identity merges",
                len(property_conflicts),
            ),
            (
                "Finalization blocker rows",
                len(blockers),
            ),
        ],
        columns=[
            "Metric",
            "Value",
        ],
    )



def apply_final_identity_lock(
    part2b_master,
    legacy_compound_id,
    preferred_name,
    cas_number,
    verification_source,
    resolution_note,
    corrected_smiles="",
):
    """
    Apply one explicitly reviewed final identity decision and clear its blocker.

    This helper is intended for a source-backed decision supplied during manual
    identity review. It does not modify the raw workbook.
    """
    out = part2b_master.copy()

    mask = out["Legacy_Compound_ID"].eq(legacy_compound_id)

    if int(mask.sum()) != 1:
        raise ValueError(
            f"Expected exactly one row for {legacy_compound_id}, "
            f"found {int(mask.sum())}."
        )

    idx = out.index[mask][0]

    out.at[idx, "Preferred Compound Name"] = preferred_name
    out.at[idx, "CAS Number"] = cas_number

    if str(corrected_smiles).strip():
        out.at[idx, "Canonical SMILES"] = str(corrected_smiles).strip()

    out.at[idx, "Identity_Action"] = "FINAL_IDENTITY_LOCK"
    out.at[idx, "Record_Status"] = "ACTIVE"
    out.at[idx, "Finalization_Blocker"] = ""

    out.at[idx, "Identity_Correction_Reason"] = _append_semicolon_values(
        out.at[idx, "Identity_Correction_Reason"],
        resolution_note,
    )

    out.at[idx, "Identity_Verification_Source"] = _append_semicolon_values(
        out.at[idx, "Identity_Verification_Source"],
        verification_source,
    )

    out.at[idx, "Source / Verification Notes"] = _append_semicolon_values(
        out.at[idx, "Source / Verification Notes"],
        verification_source,
        resolution_note,
    )

    return out


def validate_final_corrected_master(
    corrected_master,
    expected_unique_identities=1278,
):
    """
    Strict final identity validation before the corrected master is frozen.
    """
    checked = revalidate_corrected_identity_master(
        corrected_master
    )

    if len(checked) != expected_unique_identities:
        raise AssertionError(
            f"Expected {expected_unique_identities} corrected identities, "
            f"found {len(checked)}."
        )

    invalid_smiles = checked[
        ~checked["SMILES_Parse_Status"].eq("VALID")
    ]
    if not invalid_smiles.empty:
        raise AssertionError(
            f"{len(invalid_smiles)} invalid/missing SMILES remain."
        )

    duplicate_cas = make_group_table(
        checked,
        "CAS_Clean",
    )
    if not duplicate_cas.empty:
        raise AssertionError(
            f"{len(duplicate_cas)} rows remain in duplicate CAS groups."
        )

    duplicate_exact_structure = make_group_table(
        checked,
        "RDKit_Canonical_Isomeric_SMILES",
    )
    if not duplicate_exact_structure.empty:
        raise AssertionError(
            f"{len(duplicate_exact_structure)} rows remain in duplicate "
            "exact isomeric-structure groups."
        )

    blockers = checked[
        checked["Finalization_Blocker"]
        .astype(str)
        .str.strip()
        .ne("")
    ]
    if not blockers.empty:
        raise AssertionError(
            f"{len(blockers)} finalization blocker(s) remain."
        )

    malformed_present_cas = checked[
        checked["CAS_Present"]
        & ~checked["CAS_Format_Valid"]
    ]
    if not malformed_present_cas.empty:
        raise AssertionError(
            f"{len(malformed_present_cas)} present CAS values fail "
            "format/check-digit validation."
        )

    if checked["Final_Compound_ID"].duplicated().any():
        raise AssertionError(
            "Duplicate Final_Compound_ID values remain."
        )

    return checked


def build_final_identity_summary(
    corrected_master,
):
    core_cols = [
        "Critical Temperature, Tc (K)",
        "Critical Pressure, Pc (MPa)",
        "Normal Boiling Point, NBP (K)",
        "ΔHvap @ NBP (kJ/mol)",
    ]

    return pd.DataFrame(
        [
            ("Final corrected unique identities", len(corrected_master)),
            (
                "RDKit valid SMILES",
                int(
                    corrected_master["SMILES_Parse_Status"]
                    .eq("VALID")
                    .sum()
                ),
            ),
            (
                "CAS present",
                int(corrected_master["CAS_Present"].sum()),
            ),
            (
                "CAS missing",
                int((~corrected_master["CAS_Present"]).sum()),
            ),
            (
                "Present CAS failing format/check digit",
                int(
                    (
                        corrected_master["CAS_Present"]
                        & ~corrected_master["CAS_Format_Valid"]
                    ).sum()
                ),
            ),
            (
                "Rows in duplicate CAS groups",
                len(
                    make_group_table(
                        corrected_master,
                        "CAS_Clean",
                    )
                ),
            ),
            (
                "Rows in duplicate exact isomeric-structure groups",
                len(
                    make_group_table(
                        corrected_master,
                        "RDKit_Canonical_Isomeric_SMILES",
                    )
                ),
            ),
            (
                "Compounds missing >=1 core property",
                int(
                    corrected_master[core_cols]
                    .isna()
                    .any(axis=1)
                    .sum()
                ),
            ),
            (
                "Remaining finalization blockers",
                int(
                    corrected_master["Finalization_Blocker"]
                    .astype(str)
                    .str.strip()
                    .ne("")
                    .sum()
                ),
            ),
        ],
        columns=["Metric", "Value"],
    )
