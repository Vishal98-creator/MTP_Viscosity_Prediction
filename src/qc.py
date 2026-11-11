import numpy as np
import pandas as pd


def add_basic_qc_flags(
    df,
    temperature_col="Temperature K",
    viscosity_col="Viscosity mPa.s",
):
    """
    Backward-compatible basic QC helper.
    """
    out = df.copy()

    out["QC_Missing_Temperature"] = (
        out[temperature_col].isna()
    )

    out["QC_Nonpositive_Temperature"] = (
        out[temperature_col].notna()
        & (out[temperature_col] <= 0)
    )

    out["QC_Missing_Viscosity"] = (
        out[viscosity_col].isna()
    )

    out["QC_Nonpositive_Viscosity"] = (
        out[viscosity_col].notna()
        & (out[viscosity_col] <= 0)
    )

    return out


def add_log_target(
    df,
    viscosity_col="Viscosity mPa.s",
    target_col="log10_Viscosity"
):
    """
    Create log10(viscosity) only for positive viscosity values.
    Used later in Step 6.
    """
    out = df.copy()

    valid = (
        out[viscosity_col].notna()
        & (out[viscosity_col] > 0)
    )

    out[target_col] = np.nan

    out.loc[
        valid,
        target_col
    ] = np.log10(
        out.loc[
            valid,
            viscosity_col
        ]
    )

    return out


def _normalize_text(series):
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
    )


def _duplicate_subset(df):
    """
    Build a conservative definition of an exact repeated measurement.

    Different literature sources at the same T and viscosity are not
    automatically treated as duplicates if source/reference information differs.
    """
    candidates = [
        "Compound_ID",
        "Temperature K",
        "Pressure kPa",
        "Viscosity mPa.s",
        "Reference Full",
        "Experimental Method",
        "Phase",
    ]

    subset = [
        column
        for column in candidates
        if column in df.columns
        and not df[column].isna().all()
    ]

    # These three must exist to screen useful duplicates.
    required = [
        "Compound_ID",
        "Temperature K",
        "Viscosity mPa.s",
    ]

    for column in required:
        if column not in subset and column in df.columns:
            subset.append(column)

    return subset


def add_exact_duplicate_flags(df):
    """
    Flag exact repeated measurement records without deleting them.

    Step 4 is audit-only. Step 5 decides what is eligible for modeling.
    """
    out = df.copy()

    subset = _duplicate_subset(out)

    if not subset:
        out["QC_Exact_Duplicate"] = False
        out["QC_Duplicate_Group_ID"] = pd.NA
        out["QC_Duplicate_Position"] = pd.NA
        return out, subset

    duplicate_mask = out.duplicated(
        subset=subset,
        keep=False
    )

    out["QC_Exact_Duplicate"] = duplicate_mask
    out["QC_Duplicate_Group_ID"] = pd.NA
    out["QC_Duplicate_Position"] = pd.NA

    if duplicate_mask.any():
        duplicate_key = (
            out.loc[
                duplicate_mask,
                subset
            ]
            .astype("string")
            .fillna("<NA>")
            .agg("||".join, axis=1)
        )

        group_codes, _ = pd.factorize(
            duplicate_key,
            sort=True
        )

        group_ids = pd.Series(
            [
                f"DUP_{code + 1:05d}"
                for code in group_codes
            ],
            index=duplicate_key.index,
            dtype="string"
        )

        out.loc[
            duplicate_mask,
            "QC_Duplicate_Group_ID"
        ] = group_ids

        positions = (
            out.loc[
                duplicate_mask
            ]
            .groupby(
                "QC_Duplicate_Group_ID",
                sort=False
            )
            .cumcount()
            .add(1)
        )

        out.loc[
            duplicate_mask,
            "QC_Duplicate_Position"
        ] = positions.astype("Int64")

    return out, subset


def create_compound_trend_screen(
    df,
    compound_col="Compound_ID",
    temperature_col="Temperature K",
    viscosity_col="Viscosity mPa.s",
    min_unique_temperatures=3,
    relative_increase_tolerance=0.05,
):
    """
    Screen temperature-viscosity behavior at compound level.

    This is deliberately a REVIEW SCREEN, not an exclusion rule.

    For each compound:
    - aggregate replicate measurements at the same temperature using median viscosity
    - rank-correlate temperature and log10(viscosity)
    - count adjacent viscosity increases larger than the configured tolerance

    A compound is flagged REVIEW when:
    - Spearman-like rank correlation is non-negative, OR
    - at least one adjacent median-viscosity increase exceeds the tolerance

    The 5% default is a screening tolerance to avoid flagging tiny numerical scatter.
    It is not a physical acceptance criterion.
    """
    records = []

    valid = df[
        df[compound_col].notna()
        & df[temperature_col].notna()
        & df[viscosity_col].notna()
        & (df[temperature_col] > 0)
        & (df[viscosity_col] > 0)
    ].copy()

    for compound_id, group in valid.groupby(
        compound_col,
        sort=False
    ):
        aggregated = (
            group.groupby(
                temperature_col,
                as_index=False
            )[viscosity_col]
            .median()
            .sort_values(
                temperature_col
            )
            .reset_index(drop=True)
        )

        n_t = len(aggregated)

        if n_t < min_unique_temperatures:
            records.append({
                "Compound_ID": compound_id,
                "Trend_Unique_Temperatures": n_t,
                "Trend_Rank_Correlation": np.nan,
                "Trend_Large_Increase_Count": 0,
                "Trend_Max_Relative_Increase": np.nan,
                "Trend_Status": "NOT_EVALUATED",
                "Trend_Reason":
                    f"Fewer than {min_unique_temperatures} unique temperatures",
            })
            continue

        t_rank = (
            aggregated[temperature_col]
            .rank(method="average")
        )

        log_mu_rank = (
            np.log10(
                aggregated[viscosity_col]
            )
            .rank(method="average")
        )

        rank_corr = t_rank.corr(
            log_mu_rank
        )

        previous_mu = (
            aggregated[viscosity_col]
            .shift(1)
        )

        relative_change = (
            (
                aggregated[viscosity_col]
                - previous_mu
            )
            / previous_mu
        )

        increases = (
            relative_change
            > relative_increase_tolerance
        )

        increase_count = int(
            increases.fillna(False).sum()
        )

        max_increase = (
            float(
                relative_change.max()
            )
            if relative_change.notna().any()
            else np.nan
        )

        reasons = []

        if pd.notna(rank_corr) and rank_corr >= 0:
            reasons.append(
                "Non-negative T-vs-log(viscosity) rank correlation"
            )

        if increase_count > 0:
            reasons.append(
                f"{increase_count} adjacent median-viscosity increase(s) "
                f"> {relative_increase_tolerance:.0%}"
            )

        status = (
            "REVIEW"
            if reasons
            else "PASS"
        )

        records.append({
            "Compound_ID": compound_id,
            "Trend_Unique_Temperatures": n_t,
            "Trend_Rank_Correlation": rank_corr,
            "Trend_Large_Increase_Count": increase_count,
            "Trend_Max_Relative_Increase": max_increase,
            "Trend_Status": status,
            "Trend_Reason":
                "; ".join(reasons)
                if reasons
                else "Temperature-viscosity trend screening passed",
        })

    return pd.DataFrame(records)


def add_measurement_qc(
    integrated_master,
    trend_screen=None,
    temperature_col="Temperature K",
    viscosity_col="Viscosity mPa.s",
    phase_col="Phase",
    tc_col="Final_Tc_K",
):
    """
    Add Step-4 measurement-level QC flags.

    No rows are removed here.
    """
    out = add_basic_qc_flags(
        integrated_master,
        temperature_col=temperature_col,
        viscosity_col=viscosity_col,
    )

    out, duplicate_subset = (
        add_exact_duplicate_flags(out)
    )

    out["QC_Identity_Unmatched"] = (
        out["Compound_ID"].isna()
    )

    # T >= Tc is physically suspicious for an ordinary liquid record,
    # but is only flagged for review in Step 4.
    if tc_col in out.columns:
        out["QC_T_ge_Tc"] = (
            out[temperature_col].notna()
            & out[tc_col].notna()
            & (
                out[temperature_col]
                >= out[tc_col]
            )
        )
    else:
        out["QC_T_ge_Tc"] = False

    # Non-liquid textual phase labels are review flags, not auto-deletions.
    if phase_col in out.columns:
        phase_text = _normalize_text(
            out[phase_col]
        )

        non_liquid_pattern = (
            r"\bsolid\b|\bgas\b|\bvapou?r\b|\bsupercritical\b"
        )

        out["QC_NonLiquid_Phase"] = (
            phase_text
            .str.contains(
                non_liquid_pattern,
                regex=True,
                na=False
            )
        )
    else:
        out["QC_NonLiquid_Phase"] = False

    out["QC_Core_Property_Incomplete"] = (
        out.get(
            "Core_Property_Missing_Count",
            pd.Series(
                0,
                index=out.index
            )
        )
        .fillna(0)
        .gt(0)
    )

    # Join compound-level trend screening.
    if trend_screen is not None and len(trend_screen):
        trend_columns = [
            "Compound_ID",
            "Trend_Unique_Temperatures",
            "Trend_Rank_Correlation",
            "Trend_Large_Increase_Count",
            "Trend_Max_Relative_Increase",
            "Trend_Status",
            "Trend_Reason",
        ]

        out = out.merge(
            trend_screen[
                trend_columns
            ],
            on="Compound_ID",
            how="left",
            validate="many_to_one"
        )
    else:
        out["Trend_Status"] = pd.NA
        out["Trend_Reason"] = pd.NA

    out["QC_Trend_Review"] = (
        out["Trend_Status"]
        .eq("REVIEW")
    )

    hard_invalid = (
        out["QC_Missing_Temperature"]
        | out["QC_Nonpositive_Temperature"]
        | out["QC_Missing_Viscosity"]
        | out["QC_Nonpositive_Viscosity"]
    )

    review = (
        out["QC_Identity_Unmatched"]
        | out["QC_Exact_Duplicate"]
        | out["QC_T_ge_Tc"]
        | out["QC_NonLiquid_Phase"]
        | out["QC_Trend_Review"]
    )

    out["QC_Status_Step4"] = "PASS"

    out.loc[
        review,
        "QC_Status_Step4"
    ] = "REVIEW"

    out.loc[
        hard_invalid,
        "QC_Status_Step4"
    ] = "EXCLUDE_CANDIDATE"

    reason_map = [
        (
            "QC_Missing_Temperature",
            "Missing temperature"
        ),
        (
            "QC_Nonpositive_Temperature",
            "Non-positive temperature"
        ),
        (
            "QC_Missing_Viscosity",
            "Missing standardized viscosity"
        ),
        (
            "QC_Nonpositive_Viscosity",
            "Non-positive viscosity"
        ),
        (
            "QC_Identity_Unmatched",
            "Compound identity unresolved"
        ),
        (
            "QC_Exact_Duplicate",
            "Exact duplicate candidate"
        ),
        (
            "QC_T_ge_Tc",
            "Measurement temperature >= curated Tc"
        ),
        (
            "QC_NonLiquid_Phase",
            "Phase label indicates non-liquid state"
        ),
        (
            "QC_Trend_Review",
            "Compound temperature-viscosity trend requires review"
        ),
    ]

    reasons = []

    for index, row in out.iterrows():
        row_reasons = [
            label
            for column, label in reason_map
            if bool(row.get(column, False))
        ]

        reasons.append(
            "; ".join(row_reasons)
            if row_reasons
            else "No Step-4 QC issue detected"
        )

    out["QC_Reason_Step4"] = reasons

    return out, duplicate_subset


def create_qc_summary(qc_df):
    """
    Compact Step-4 QC summary.
    """
    rows = [
        {
            "Metric": "Total measurement rows",
            "Count": int(len(qc_df)),
        },
        {
            "Metric": "PASS rows",
            "Count": int(
                qc_df[
                    "QC_Status_Step4"
                ].eq("PASS").sum()
            ),
        },
        {
            "Metric": "REVIEW rows",
            "Count": int(
                qc_df[
                    "QC_Status_Step4"
                ].eq("REVIEW").sum()
            ),
        },
        {
            "Metric": "EXCLUDE_CANDIDATE rows",
            "Count": int(
                qc_df[
                    "QC_Status_Step4"
                ].eq(
                    "EXCLUDE_CANDIDATE"
                ).sum()
            ),
        },
    ]

    flag_columns = [
        "QC_Missing_Temperature",
        "QC_Nonpositive_Temperature",
        "QC_Missing_Viscosity",
        "QC_Nonpositive_Viscosity",
        "QC_Identity_Unmatched",
        "QC_Exact_Duplicate",
        "QC_T_ge_Tc",
        "QC_NonLiquid_Phase",
        "QC_Trend_Review",
        "QC_Core_Property_Incomplete",
    ]

    for column in flag_columns:
        if column in qc_df.columns:
            rows.append({
                "Metric": column,
                "Count": int(
                    qc_df[column]
                    .fillna(False)
                    .sum()
                ),
            })

    return pd.DataFrame(rows)


def create_duplicate_audit(qc_df):
    """
    Return all exact duplicate candidates.
    """
    return (
        qc_df[
            qc_df[
                "QC_Exact_Duplicate"
            ]
        ]
        .sort_values(
            [
                "QC_Duplicate_Group_ID",
                "QC_Duplicate_Position"
            ]
        )
        .copy()
    )


def create_invalid_measurement_audit(qc_df):
    """
    Return hard-invalid measurement rows.
    """
    mask = (
        qc_df["QC_Missing_Temperature"]
        | qc_df["QC_Nonpositive_Temperature"]
        | qc_df["QC_Missing_Viscosity"]
        | qc_df["QC_Nonpositive_Viscosity"]
    )

    return qc_df[mask].copy()


def create_phase_review_audit(qc_df):
    return (
        qc_df[
            qc_df[
                "QC_NonLiquid_Phase"
            ]
        ]
        .copy()
    )


def create_tc_review_audit(qc_df):
    return (
        qc_df[
            qc_df[
                "QC_T_ge_Tc"
            ]
        ]
        .copy()
    )
