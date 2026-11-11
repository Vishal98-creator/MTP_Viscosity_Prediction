import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from pathlib import Path


def validate_phase6_dataset(
    df,
    expected_rows=10202,
    expected_unique_compounds=1276,
    compound_col="Compound_ID",
    target_col="log10_Viscosity",
    viscosity_col="Viscosity mPa.s",
    temperature_col="Temperature K",
):
    checks = [
        {"Check": "Row count", "Observed": len(df), "Expected": expected_rows,
         "Pass": len(df) == expected_rows},
        {"Check": "Unique compounds",
         "Observed": df[compound_col].nunique(dropna=True),
         "Expected": expected_unique_compounds,
         "Pass": df[compound_col].nunique(dropna=True) == expected_unique_compounds},
        {"Check": "Missing Compound_ID",
         "Observed": int(df[compound_col].isna().sum()),
         "Expected": 0,
         "Pass": int(df[compound_col].isna().sum()) == 0},
        {"Check": f"Missing {target_col}",
         "Observed": int(df[target_col].isna().sum()),
         "Expected": 0,
         "Pass": int(df[target_col].isna().sum()) == 0},
        {"Check": f"Non-positive {viscosity_col}",
         "Observed": int((df[viscosity_col] <= 0).sum()),
         "Expected": 0,
         "Pass": int((df[viscosity_col] <= 0).sum()) == 0},
        {"Check": f"Non-positive {temperature_col}",
         "Observed": int((df[temperature_col] <= 0).sum()),
         "Expected": 0,
         "Pass": int((df[temperature_col] <= 0).sum()) == 0},
    ]
    return pd.DataFrame(checks)


def create_dataset_summary(
    df,
    compound_col="Compound_ID",
    cas_col="Final_CAS",
    smiles_col="Final_SMILES",
    class_col="Final_Assigned_Group",
    temperature_col="Temperature K",
    viscosity_col="Viscosity mPa.s",
    target_col="log10_Viscosity",
):
    return pd.DataFrame([
        {"Metric": "Total measurement rows", "Value": int(len(df))},
        {"Metric": "Unique compounds", "Value": int(df[compound_col].nunique(dropna=True))},
        {"Metric": "Unique CAS numbers", "Value": int(df[cas_col].nunique(dropna=True))},
        {"Metric": "Unique canonical SMILES", "Value": int(df[smiles_col].nunique(dropna=True))},
        {"Metric": "Chemical classes", "Value": int(df[class_col].nunique(dropna=True))},
        {"Metric": "Temperature minimum (K)", "Value": float(df[temperature_col].min())},
        {"Metric": "Temperature median (K)", "Value": float(df[temperature_col].median())},
        {"Metric": "Temperature maximum (K)", "Value": float(df[temperature_col].max())},
        {"Metric": "Viscosity minimum (mPa.s)", "Value": float(df[viscosity_col].min())},
        {"Metric": "Viscosity median (mPa.s)", "Value": float(df[viscosity_col].median())},
        {"Metric": "Viscosity maximum (mPa.s)", "Value": float(df[viscosity_col].max())},
        {"Metric": "log10 viscosity minimum", "Value": float(df[target_col].min())},
        {"Metric": "log10 viscosity median", "Value": float(df[target_col].median())},
        {"Metric": "log10 viscosity maximum", "Value": float(df[target_col].max())},
    ])


def create_class_distribution_tables(
    df,
    class_col="Final_Assigned_Group",
    compound_col="Compound_ID",
):
    compound_level = (
        df[[compound_col, class_col]]
        .drop_duplicates(subset=[compound_col])
        .groupby(class_col, dropna=False)
        .size()
        .rename("Unique_Compound_Count")
        .reset_index()
        .sort_values("Unique_Compound_Count", ascending=False)
        .reset_index(drop=True)
    )
    measurement_level = (
        df.groupby(class_col, dropna=False)
        .size()
        .rename("Measurement_Row_Count")
        .reset_index()
        .sort_values("Measurement_Row_Count", ascending=False)
        .reset_index(drop=True)
    )
    compound_level["Compound_Percent"] = (
        100 * compound_level["Unique_Compound_Count"]
        / compound_level["Unique_Compound_Count"].sum()
    )
    measurement_level["Measurement_Percent"] = (
        100 * measurement_level["Measurement_Row_Count"]
        / measurement_level["Measurement_Row_Count"].sum()
    )
    return compound_level, measurement_level


def create_measurements_per_compound(
    df,
    compound_col="Compound_ID",
    name_col="Final_Preferred_Compound_Name",
    class_col="Final_Assigned_Group",
):
    return (
        df.groupby([compound_col, name_col, class_col], dropna=False)
        .size()
        .rename("Measurement_Count")
        .reset_index()
        .sort_values("Measurement_Count", ascending=False)
        .reset_index(drop=True)
    )


def create_measurements_per_compound_summary(measurements_per_compound):
    s = measurements_per_compound["Measurement_Count"].astype(float)
    return pd.DataFrame([
        {"Metric": "Minimum", "Value": float(s.min())},
        {"Metric": "Q1", "Value": float(s.quantile(0.25))},
        {"Metric": "Median", "Value": float(s.median())},
        {"Metric": "Mean", "Value": float(s.mean())},
        {"Metric": "Q3", "Value": float(s.quantile(0.75))},
        {"Metric": "Maximum", "Value": float(s.max())},
    ])


def save_class_distribution_plot(table, x_col, y_col, title, ylabel, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(table[x_col].astype(str), table[y_col].astype(float))
    ax.set_title(title)
    ax.set_xlabel("Chemical class")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    for i, value in enumerate(table[y_col].astype(float)):
        ax.text(i, value, f"{int(value)}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def save_measurements_per_compound_plot(measurements_per_compound, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    values = measurements_per_compound["Measurement_Count"].astype(float)
    ax.hist(values, bins="auto")
    ax.set_title("Distribution of Measurements per Compound")
    ax.set_xlabel("Number of temperature-viscosity measurements")
    ax.set_ylabel("Number of compounds")
    median_value = float(values.median())
    ax.axvline(median_value, linestyle="--", linewidth=1.5,
               label=f"Median = {median_value:.1f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax

def create_core_distribution_summary(
    df,
    temperature_col="Temperature K",
    viscosity_col="Viscosity mPa.s",
    target_col="log10_Viscosity",
):
    rows = []
    for column, label in [
        (temperature_col, "Temperature (K)"),
        (viscosity_col, "Viscosity (mPa.s)"),
        (target_col, "log10(Viscosity)"),
    ]:
        s = df[column].dropna().astype(float)
        rows.append({
            "Variable": label,
            "Count": int(s.shape[0]),
            "Minimum": float(s.min()),
            "Q1": float(s.quantile(0.25)),
            "Median": float(s.median()),
            "Mean": float(s.mean()),
            "Q3": float(s.quantile(0.75)),
            "Maximum": float(s.max()),
            "Std_Dev": float(s.std()),
            "Skewness": float(s.skew()),
        })
    return pd.DataFrame(rows)


def save_temperature_distribution_plot(
    df,
    output_path,
    temperature_col="Temperature K",
):
    fig, ax = plt.subplots(figsize=(8, 5))
    values = df[temperature_col].dropna().astype(float)
    ax.hist(values, bins="auto")
    ax.set_title("Distribution of Experimental Temperature")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Number of measurements")
    median_value = float(values.median())
    ax.axvline(
        median_value,
        linestyle="--",
        linewidth=1.5,
        label=f"Median = {median_value:.1f} K"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def save_raw_viscosity_distribution_plot(
    df,
    output_path,
    viscosity_col="Viscosity mPa.s",
    n_bins=50,
):
    """
    Save the raw-viscosity histogram using logarithmically spaced bins.

    The original viscosity values are preserved. Log-spaced bins and a
    logarithmic x-axis are used only so that measurements spanning several
    orders of magnitude are displayed correctly.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    values = df[viscosity_col].dropna().astype(float)
    values = values[values > 0]

    if values.empty:
        raise ValueError(
            f"No positive values available in {viscosity_col}."
        )

    vmin = float(values.min())
    vmax = float(values.max())

    log_bins = np.logspace(
        np.log10(vmin),
        np.log10(vmax),
        n_bins + 1
    )

    ax.hist(
        values,
        bins=log_bins
    )

    ax.set_xscale("log")
    ax.set_xlim(vmin, vmax)
    ax.set_title("Distribution of Raw Dynamic Viscosity")
    ax.set_xlabel("Viscosity (mPa.s) — logarithmic x-axis")
    ax.set_ylabel("Number of measurements")

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax


def save_log_viscosity_distribution_plot(
    df,
    output_path,
    target_col="log10_Viscosity",
):
    fig, ax = plt.subplots(figsize=(8, 5))
    values = df[target_col].dropna().astype(float)
    ax.hist(values, bins="auto")
    ax.set_title("Distribution of log10-Transformed Viscosity")
    ax.set_xlabel("log10(Viscosity / mPa.s)")
    ax.set_ylabel("Number of measurements")
    median_value = float(values.median())
    ax.axvline(
        median_value,
        linestyle="--",
        linewidth=1.5,
        label=f"Median = {median_value:.3f}"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def save_log_viscosity_vs_temperature_plot(
    df,
    output_path,
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(
        df[temperature_col].astype(float),
        df[target_col].astype(float),
        alpha=0.25,
        s=12
    )
    ax.set_title("Global Temperature–Viscosity Relationship")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("log10(Viscosity / mPa.s)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def save_log_viscosity_vs_inverse_temperature_plot(
    df,
    output_path,
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    inverse_temperature = 1000.0 / df[temperature_col].astype(float)
    ax.scatter(
        inverse_temperature,
        df[target_col].astype(float),
        alpha=0.25,
        s=12
    )
    ax.set_title("log10(Viscosity) versus Inverse Temperature")
    ax.set_xlabel("1000 / T (K⁻¹)")
    ax.set_ylabel("log10(Viscosity / mPa.s)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def create_global_temperature_target_relationships(
    df,
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
):
    temp = df[temperature_col].astype(float)
    inv_temp = 1.0 / temp
    target = df[target_col].astype(float)

    return pd.DataFrame([
        {
            "Relationship": "Temperature vs log10_Viscosity",
            "Pearson_r": float(temp.corr(target, method="pearson")),
            "Spearman_rho": float(temp.corr(target, method="spearman")),
        },
        {
            "Relationship": "1/Temperature vs log10_Viscosity",
            "Pearson_r": float(inv_temp.corr(target, method="pearson")),
            "Spearman_rho": float(inv_temp.corr(target, method="spearman")),
        },
    ])


def create_raw_viscosity_zoom_audit(
    df,
    viscosity_col="Viscosity mPa.s",
    upper_percentile=99.5,
):
    """
    Create an audit summary for the zoomed raw-viscosity plot.

    The zoom affects visualization only. No observations are removed from the
    modeling dataset.
    """
    values = df[viscosity_col].dropna().astype(float)
    values = values[values > 0]

    cutoff = float(
        values.quantile(
            upper_percentile / 100.0
        )
    )

    shown = int((values <= cutoff).sum())
    above = int((values > cutoff).sum())
    total = int(values.shape[0])

    return pd.DataFrame([
        {
            "Zoom_Percentile": upper_percentile,
            "Upper_Cutoff_mPa_s": cutoff,
            "Measurements_Shown": shown,
            "Measurements_Above_Cutoff": above,
            "Total_Positive_Measurements": total,
            "Percent_Shown": 100.0 * shown / total,
            "Percent_Above_Cutoff": 100.0 * above / total,
        }
    ])


def save_raw_viscosity_zoomed_plot(
    df,
    output_path,
    viscosity_col="Viscosity mPa.s",
    upper_percentile=99.5,
    n_bins=45,
):
    """
    Save a zoomed raw-viscosity histogram up to a chosen upper percentile.

    Only the displayed x-range is restricted. The original dataset is not
    filtered or modified.
    """
    values = df[viscosity_col].dropna().astype(float)
    values = values[values > 0]

    if values.empty:
        raise ValueError(
            f"No positive values available in {viscosity_col}."
        )

    cutoff = float(
        values.quantile(
            upper_percentile / 100.0
        )
    )

    shown_values = values[
        values <= cutoff
    ]

    vmin = float(
        shown_values.min()
    )
    vmax = float(
        shown_values.max()
    )

    log_bins = np.logspace(
        np.log10(vmin),
        np.log10(vmax),
        n_bins + 1
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.hist(
        shown_values,
        bins=log_bins
    )

    ax.set_xscale("log")
    ax.set_xlim(vmin, vmax)

    ax.set_title(
        f"Zoomed Raw Viscosity Distribution "
        f"(up to {upper_percentile:.1f}th percentile)"
    )
    ax.set_xlabel(
        "Viscosity (mPa.s) — logarithmic x-axis"
    )
    ax.set_ylabel(
        "Number of measurements"
    )

    omitted = int(
        (values > cutoff).sum()
    )

    ax.text(
        0.98,
        0.95,
        f"Visualization only\n"
        f"Upper cutoff = {cutoff:.4g} mPa.s\n"
        f"Points above cutoff = {omitted}",
        transform=ax.transAxes,
        ha="right",
        va="top"
    )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax



def create_classwise_target_summary(
    df,
    class_col="Final_Assigned_Group",
    target_col="log10_Viscosity",
    temperature_col="Temperature K",
    compound_col="Compound_ID",
):
    """Summarize class-wise coverage and target behavior."""
    rows = []

    for class_name, group in df.groupby(class_col, dropna=False):
        target = group[target_col].dropna().astype(float)
        temp = group[temperature_col].dropna().astype(float)

        rows.append({
            "Chemical_Class": class_name,
            "Measurement_Rows": int(len(group)),
            "Unique_Compounds": int(group[compound_col].nunique(dropna=True)),
            "Temperature_Min_K": float(temp.min()),
            "Temperature_Median_K": float(temp.median()),
            "Temperature_Max_K": float(temp.max()),
            "log10_Viscosity_Min": float(target.min()),
            "log10_Viscosity_Median": float(target.median()),
            "log10_Viscosity_Mean": float(target.mean()),
            "log10_Viscosity_Max": float(target.max()),
        })

    return (
        pd.DataFrame(rows)
        .sort_values("Unique_Compounds", ascending=False)
        .reset_index(drop=True)
    )


def save_classwise_log_viscosity_boxplot(
    df,
    output_path,
    class_col="Final_Assigned_Group",
    target_col="log10_Viscosity",
):
    """Save class-wise boxplot of log10 viscosity."""
    class_order = (
        df[class_col]
        .dropna()
        .value_counts()
        .index
        .tolist()
    )

    data = [
        df.loc[df[class_col] == class_name, target_col]
        .dropna()
        .astype(float)
        .values
        for class_name in class_order
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.boxplot(data, tick_labels=class_order, showfliers=False)
    ax.set_title("Class-wise Distribution of log10-Viscosity")
    ax.set_xlabel("Chemical class")
    ax.set_ylabel("log10(Viscosity / mPa.s)")
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def save_classwise_temperature_target_scatter(
    df,
    output_path,
    class_col="Final_Assigned_Group",
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
):
    """Save temperature vs target scatter separated by chemical class."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for class_name, group in df.groupby(class_col, dropna=False):
        ax.scatter(
            group[temperature_col].astype(float),
            group[target_col].astype(float),
            s=12,
            alpha=0.20,
            label=str(class_name),
        )

    ax.set_title("Temperature–Viscosity Coverage by Chemical Class")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("log10(Viscosity / mPa.s)")
    ax.legend(title="Chemical class")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def select_representative_compounds(
    df,
    n_per_class=2,
    min_measurements=5,
    compound_col="Compound_ID",
    name_col="Final_Preferred_Compound_Name",
    class_col="Final_Assigned_Group",
    temperature_col="Temperature K",
):
    """
    Select representative compounds deterministically using measurement count
    first and temperature span second. Used only for visualization.
    """
    stats = (
        df.groupby([compound_col, name_col, class_col], dropna=False)
        .agg(
            Measurement_Count=(temperature_col, "size"),
            Unique_Temperatures=(temperature_col, "nunique"),
            Temperature_Min_K=(temperature_col, "min"),
            Temperature_Max_K=(temperature_col, "max"),
        )
        .reset_index()
    )

    stats["Temperature_Span_K"] = (
        stats["Temperature_Max_K"] - stats["Temperature_Min_K"]
    )

    eligible = stats[stats["Measurement_Count"] >= min_measurements].copy()
    selections = []

    for class_name, group in eligible.groupby(class_col, dropna=False):
        chosen = (
            group.sort_values(
                ["Measurement_Count", "Temperature_Span_K", compound_col],
                ascending=[False, False, True],
            )
            .head(n_per_class)
            .copy()
        )
        selections.append(chosen)

    if not selections:
        return pd.DataFrame(columns=stats.columns)

    return (
        pd.concat(selections, ignore_index=True)
        .sort_values([class_col, "Measurement_Count"], ascending=[True, False])
        .reset_index(drop=True)
    )


def save_representative_compound_curves(
    df,
    selected_compounds,
    output_dir,
    compound_col="Compound_ID",
    name_col="Final_Preferred_Compound_Name",
    class_col="Final_Assigned_Group",
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
):
    """Save one representative temperature-viscosity curve figure per class."""
    output_paths = []

    for class_name, class_selection in selected_compounds.groupby(class_col, dropna=False):
        fig, ax = plt.subplots(figsize=(8, 5.5))

        for _, row in class_selection.iterrows():
            compound_id = row[compound_col]
            compound_name = row[name_col]

            subset = df.loc[
                df[compound_col] == compound_id,
                [temperature_col, target_col],
            ].dropna()

            plot_data = (
                subset.groupby(temperature_col, as_index=False)[target_col]
                .median()
                .sort_values(temperature_col)
            )

            ax.plot(
                plot_data[temperature_col].astype(float),
                plot_data[target_col].astype(float),
                marker="o",
                linewidth=1.5,
                label=f"{compound_name} ({compound_id})",
            )

        ax.set_title(f"Representative Temperature–Viscosity Curves: {class_name}")
        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel("log10(Viscosity / mPa.s)")
        ax.legend()
        fig.tight_layout()

        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", str(class_name).strip()).strip("_").lower()
        output_path = Path(output_dir) / f"representative_curves_{safe_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        output_paths.append(output_path)

    return output_paths


def create_thermophysical_property_coverage(
    df,
    compound_col="Compound_ID",
    class_col="Final_Assigned_Group",
    property_map=None,
):
    """Calculate core thermophysical-property coverage."""
    if property_map is None:
        property_map = {
            "Critical temperature (Tc)": "Final_Tc_K",
            "Critical pressure (Pc)": "Final_Pc_MPa",
            "Normal boiling point (Tb/NBP)": "Final_NBP_K",
            "DeltaHvap at NBP": "Final_DeltaHvap_NBP_kJ_mol",
        }

    compound_level = df.drop_duplicates(subset=[compound_col]).copy()
    overall_rows = []

    for label, column in property_map.items():
        if column not in df.columns:
            continue

        overall_rows.append({
            "Property": label,
            "Column": column,
            "Unique_Compounds_Available": int(compound_level[column].notna().sum()),
            "Unique_Compounds_Total": int(len(compound_level)),
            "Unique_Compound_Coverage_Percent": float(100.0 * compound_level[column].notna().mean()),
            "Measurement_Rows_Available": int(df[column].notna().sum()),
            "Measurement_Rows_Total": int(len(df)),
            "Measurement_Coverage_Percent": float(100.0 * df[column].notna().mean()),
        })

    overall = pd.DataFrame(overall_rows)
    class_rows = []

    for class_name, group in compound_level.groupby(class_col, dropna=False):
        for label, column in property_map.items():
            if column not in group.columns:
                continue
            class_rows.append({
                "Chemical_Class": class_name,
                "Property": label,
                "Available_Compounds": int(group[column].notna().sum()),
                "Total_Compounds": int(len(group)),
                "Coverage_Percent": float(100.0 * group[column].notna().mean()),
            })

    return overall, pd.DataFrame(class_rows)


def save_thermophysical_coverage_plot(coverage_table, output_path):
    """Save unique-compound thermophysical-property coverage bar chart."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(
        coverage_table["Property"].astype(str),
        coverage_table["Unique_Compound_Coverage_Percent"].astype(float),
    )

    ax.set_title("Thermophysical-Property Coverage Across Unique Compounds")
    ax.set_xlabel("Thermophysical property")
    ax.set_ylabel("Unique-compound coverage (%)")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", rotation=20)

    for i, value in enumerate(coverage_table["Unique_Compound_Coverage_Percent"].astype(float)):
        ax.text(i, value, f"{value:.1f}%", ha="center", va="bottom")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig, ax


def create_unique_compound_thermo_table(
    df,
    compound_col="Compound_ID",
    name_col="Final_Preferred_Compound_Name",
    class_col="Final_Assigned_Group",
    property_map=None,
):
    """
    Create one row per unique compound for thermophysical-property EDA.

    Static properties are analyzed at compound level so compounds with many
    viscosity measurements do not receive extra weight.
    """
    if property_map is None:
        property_map = {
            "Critical temperature (Tc)": "Final_Tc_K",
            "Critical pressure (Pc)": "Final_Pc_MPa",
            "Normal boiling point (Tb/NBP)": "Final_NBP_K",
            "DeltaHvap at NBP": "Final_DeltaHvap_NBP_kJ_mol",
        }

    keep_columns = [
        compound_col,
        name_col,
        class_col,
        *property_map.values(),
    ]

    keep_columns = [
        column
        for column in keep_columns
        if column in df.columns
    ]

    return (
        df[keep_columns]
        .drop_duplicates(subset=[compound_col])
        .copy()
        .reset_index(drop=True)
    )


def create_thermophysical_distribution_summary(
    compound_df,
    property_map=None,
):
    """
    Summary statistics for the main static thermophysical properties.
    """
    if property_map is None:
        property_map = {
            "Critical temperature (Tc)": "Final_Tc_K",
            "Critical pressure (Pc)": "Final_Pc_MPa",
            "Normal boiling point (Tb/NBP)": "Final_NBP_K",
            "DeltaHvap at NBP": "Final_DeltaHvap_NBP_kJ_mol",
        }

    rows = []

    for label, column in property_map.items():
        if column not in compound_df.columns:
            continue

        values = (
            compound_df[column]
            .dropna()
            .astype(float)
        )

        rows.append({
            "Property": label,
            "Column": column,
            "Available_Compounds": int(values.shape[0]),
            "Minimum": float(values.min()),
            "Q1": float(values.quantile(0.25)),
            "Median": float(values.median()),
            "Mean": float(values.mean()),
            "Q3": float(values.quantile(0.75)),
            "Maximum": float(values.max()),
            "Std_Dev": float(values.std()),
            "Skewness": float(values.skew()),
        })

    return pd.DataFrame(rows)


def save_single_property_distribution_plot(
    compound_df,
    property_col,
    property_label,
    x_label,
    output_path,
    bins=35,
):
    """
    Save a histogram for one thermophysical property at unique-compound level.
    """
    values = (
        compound_df[property_col]
        .dropna()
        .astype(float)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        values,
        bins=bins
    )

    median_value = float(
        values.median()
    )

    ax.axvline(
        median_value,
        linestyle="--",
        linewidth=1.5,
        label=f"Median = {median_value:.3g}"
    )

    ax.set_title(
        f"Distribution of {property_label}"
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel("Number of unique compounds")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax


def create_property_target_compound_table(
    df,
    compound_col="Compound_ID",
    name_col="Final_Preferred_Compound_Name",
    class_col="Final_Assigned_Group",
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
    property_map=None,
):
    """
    Create one row per compound for exploratory property-target relationships.

    The response is the median log10 viscosity across that compound's retained
    measurements. Median measurement temperature is also retained to make the
    temperature dependence explicit in later interpretation.
    """
    if property_map is None:
        property_map = {
            "Critical temperature (Tc)": "Final_Tc_K",
            "Critical pressure (Pc)": "Final_Pc_MPa",
            "Normal boiling point (Tb/NBP)": "Final_NBP_K",
            "DeltaHvap at NBP": "Final_DeltaHvap_NBP_kJ_mol",
        }

    aggregation = {
        name_col: "first",
        class_col: "first",
        temperature_col: "median",
        target_col: "median",
    }

    for column in property_map.values():
        if column in df.columns:
            aggregation[column] = "first"

    table = (
        df.groupby(
            compound_col,
            dropna=False
        )
        .agg(aggregation)
        .reset_index()
        .rename(
            columns={
                temperature_col: "Median_Measurement_Temperature_K",
                target_col: "Median_log10_Viscosity",
            }
        )
    )

    return table


def create_property_target_association_table(
    compound_target_df,
    property_map=None,
    target_col="Median_log10_Viscosity",
):
    """
    Descriptive Pearson and Spearman associations at unique-compound level.

    These values are exploratory only because viscosity remains temperature
    dependent and compounds have different experimental temperature coverage.
    """
    if property_map is None:
        property_map = {
            "Critical temperature (Tc)": "Final_Tc_K",
            "Critical pressure (Pc)": "Final_Pc_MPa",
            "Normal boiling point (Tb/NBP)": "Final_NBP_K",
            "DeltaHvap at NBP": "Final_DeltaHvap_NBP_kJ_mol",
        }

    rows = []

    for label, column in property_map.items():
        if column not in compound_target_df.columns:
            continue

        pair = (
            compound_target_df[
                [column, target_col]
            ]
            .dropna()
            .astype(float)
        )

        rows.append({
            "Property": label,
            "Column": column,
            "Compounds_Used": int(len(pair)),
            "Pearson_r": float(
                pair[column].corr(
                    pair[target_col],
                    method="pearson"
                )
            ),
            "Spearman_rho": float(
                pair[column].corr(
                    pair[target_col],
                    method="spearman"
                )
            ),
        })

    return pd.DataFrame(rows)


def save_property_target_scatter(
    compound_target_df,
    property_col,
    property_label,
    x_label,
    output_path,
    target_col="Median_log10_Viscosity",
):
    """
    Save one unique-compound scatter plot for a static property versus median
    log10 viscosity.
    """
    plot_data = (
        compound_target_df[
            [property_col, target_col]
        ]
        .dropna()
        .astype(float)
    )

    fig, ax = plt.subplots(figsize=(8, 5.5))

    ax.scatter(
        plot_data[property_col],
        plot_data[target_col],
        s=18,
        alpha=0.35
    )

    ax.set_title(
        f"{property_label} vs Median log10-Viscosity"
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(
        "Median log10(Viscosity / mPa.s) per compound"
    )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax


def create_core_property_missingness_tables(
    compound_df,
    class_col="Final_Assigned_Group",
    property_map=None,
):
    """
    Create overall, class-wise, and pattern-level missingness summaries for the
    main thermophysical properties at unique-compound level.
    """
    if property_map is None:
        property_map = {
            "Critical temperature (Tc)": "Final_Tc_K",
            "Critical pressure (Pc)": "Final_Pc_MPa",
            "Normal boiling point (Tb/NBP)": "Final_NBP_K",
            "DeltaHvap at NBP": "Final_DeltaHvap_NBP_kJ_mol",
        }

    total_compounds = len(compound_df)

    overall_rows = []

    for label, column in property_map.items():
        if column not in compound_df.columns:
            continue

        missing_count = int(
            compound_df[column]
            .isna()
            .sum()
        )

        overall_rows.append({
            "Property": label,
            "Column": column,
            "Missing_Compounds": missing_count,
            "Available_Compounds": int(
                total_compounds - missing_count
            ),
            "Total_Compounds": int(total_compounds),
            "Missing_Percent": float(
                100.0 * missing_count / total_compounds
            ),
            "Coverage_Percent": float(
                100.0 * (total_compounds - missing_count)
                / total_compounds
            ),
        })

    overall = pd.DataFrame(overall_rows)

    class_rows = []

    for class_name, group in compound_df.groupby(
        class_col,
        dropna=False
    ):
        for label, column in property_map.items():
            if column not in group.columns:
                continue

            missing_count = int(
                group[column]
                .isna()
                .sum()
            )

            class_rows.append({
                "Chemical_Class": class_name,
                "Property": label,
                "Missing_Compounds": missing_count,
                "Total_Compounds": int(len(group)),
                "Missing_Percent": float(
                    100.0 * missing_count / len(group)
                ),
            })

    by_class = pd.DataFrame(class_rows)

    property_columns = [
        column
        for column in property_map.values()
        if column in compound_df.columns
    ]

    pattern_frame = compound_df[
        property_columns
    ].isna().copy()

    pattern_frame.columns = [
        f"Missing_{column}"
        for column in pattern_frame.columns
    ]

    pattern_frame["Missing_Property_Count"] = (
        pattern_frame.sum(axis=1)
    )

    patterns = (
        pattern_frame
        .value_counts(dropna=False)
        .rename("Unique_Compound_Count")
        .reset_index()
        .sort_values(
            ["Missing_Property_Count", "Unique_Compound_Count"],
            ascending=[False, False]
        )
        .reset_index(drop=True)
    )

    return overall, by_class, patterns


def save_core_property_missingness_plot(
    missingness_table,
    output_path,
):
    """
    Save missing unique-compound counts for each core thermophysical property.
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.bar(
        missingness_table["Property"].astype(str),
        missingness_table["Missing_Compounds"].astype(float)
    )

    ax.set_title(
        "Missing Core Thermophysical Properties"
    )
    ax.set_xlabel(
        "Thermophysical property"
    )
    ax.set_ylabel(
        "Number of unique compounds with missing value"
    )
    ax.tick_params(
        axis="x",
        rotation=20
    )

    for index, row in missingness_table.reset_index(drop=True).iterrows():
        ax.text(
            index,
            float(row["Missing_Compounds"]),
            f'{int(row["Missing_Compounds"])}',
            ha="center",
            va="bottom"
        )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax


def find_first_existing_column(
    df,
    candidates,
):
    """
    Return the first candidate column present in the dataframe.
    """
    for column in candidates:
        if column in df.columns:
            return column
    return None


def create_pressure_summary(
    df,
    pressure_candidates=None,
    compound_col="Compound_ID",
):
    """
    Summarize available experimental pressure data without imposing any
    pressure-based exclusion rule.
    """
    if pressure_candidates is None:
        pressure_candidates = [
            "Pressure kPa",
            "Pressure (kPa)",
            "Pressure_kPa",
            "Pressure",
            "Experimental Pressure kPa",
        ]

    pressure_col = find_first_existing_column(
        df,
        pressure_candidates
    )

    if pressure_col is None:
        return None, pd.DataFrame([{
            "Pressure_Column": None,
            "Measurement_Rows_With_Pressure": 0,
            "Measurement_Rows_Total": int(len(df)),
            "Pressure_Coverage_Percent": 0.0,
            "Unique_Compounds_With_Pressure": 0,
            "Pressure_Min": np.nan,
            "Pressure_Q1": np.nan,
            "Pressure_Median": np.nan,
            "Pressure_Mean": np.nan,
            "Pressure_Q3": np.nan,
            "Pressure_Max": np.nan,
        }])

    values = pd.to_numeric(
        df[pressure_col],
        errors="coerce"
    )

    valid = values.dropna()

    compounds_with_pressure = (
        df.loc[
            values.notna(),
            compound_col
        ]
        .nunique(dropna=True)
    )

    if valid.empty:
        summary = pd.DataFrame([{
            "Pressure_Column": pressure_col,
            "Measurement_Rows_With_Pressure": 0,
            "Measurement_Rows_Total": int(len(df)),
            "Pressure_Coverage_Percent": 0.0,
            "Unique_Compounds_With_Pressure": int(compounds_with_pressure),
            "Pressure_Min": np.nan,
            "Pressure_Q1": np.nan,
            "Pressure_Median": np.nan,
            "Pressure_Mean": np.nan,
            "Pressure_Q3": np.nan,
            "Pressure_Max": np.nan,
        }])
        return pressure_col, summary

    summary = pd.DataFrame([{
        "Pressure_Column": pressure_col,
        "Measurement_Rows_With_Pressure": int(valid.shape[0]),
        "Measurement_Rows_Total": int(len(df)),
        "Pressure_Coverage_Percent": float(
            100.0 * valid.shape[0] / len(df)
        ),
        "Unique_Compounds_With_Pressure": int(compounds_with_pressure),
        "Pressure_Min": float(valid.min()),
        "Pressure_Q1": float(valid.quantile(0.25)),
        "Pressure_Median": float(valid.median()),
        "Pressure_Mean": float(valid.mean()),
        "Pressure_Q3": float(valid.quantile(0.75)),
        "Pressure_Max": float(valid.max()),
    }])

    return pressure_col, summary


def save_pressure_distribution_plot(
    df,
    pressure_col,
    output_path,
):
    """
    Save the distribution of reported experimental pressure values.
    """
    if pressure_col is None:
        return None, None

    values = pd.to_numeric(
        df[pressure_col],
        errors="coerce"
    ).dropna()

    if values.empty:
        return None, None

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.hist(
        values,
        bins="auto"
    )

    ax.set_title(
        "Distribution of Reported Experimental Pressure"
    )
    ax.set_xlabel(
        f"{pressure_col}"
    )
    ax.set_ylabel(
        "Number of measurements with reported pressure"
    )

    median_value = float(
        values.median()
    )

    ax.axvline(
        median_value,
        linestyle="--",
        linewidth=1.5,
        label=f"Median = {median_value:.3g}"
    )

    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax


def derive_trend_review_summary(
    df,
    compound_col="Compound_ID",
    name_col="Final_Preferred_Compound_Name",
    class_col="Final_Assigned_Group",
    temperature_col="Temperature K",
    viscosity_col="Viscosity mPa.s",
    increase_tolerance_fraction=0.05,
    min_unique_temperatures=3,
):
    """
    Re-screen retained compounds for local viscosity increases with increasing
    temperature.

    Same-temperature replicates are collapsed by median for screening only.
    This reproduces the logic conceptually used during QC, but operates on the
    final EDA dataset.
    """
    rows = []

    for compound_id, group in df.groupby(
        compound_col,
        dropna=False
    ):
        subset = (
            group[
                [temperature_col, viscosity_col]
            ]
            .dropna()
            .copy()
        )

        if subset.empty:
            continue

        curve = (
            subset.groupby(
                temperature_col,
                as_index=False
            )[viscosity_col]
            .median()
            .sort_values(
                temperature_col
            )
        )

        if curve[
            temperature_col
        ].nunique() < min_unique_temperatures:
            continue

        viscosity = (
            curve[viscosity_col]
            .astype(float)
            .to_numpy()
        )

        temperature = (
            curve[temperature_col]
            .astype(float)
            .to_numpy()
        )

        previous = viscosity[:-1]
        current = viscosity[1:]

        valid_previous = (
            previous > 0
        )

        fractional_change = np.full(
            current.shape,
            np.nan,
            dtype=float
        )

        fractional_change[
            valid_previous
        ] = (
            current[valid_previous]
            - previous[valid_previous]
        ) / previous[valid_previous]

        reversal_mask = (
            fractional_change
            > increase_tolerance_fraction
        )

        reversal_count = int(
            np.nansum(reversal_mask)
        )

        max_increase_percent = (
            float(
                np.nanmax(
                    fractional_change
                )
                * 100.0
            )
            if np.isfinite(
                fractional_change
            ).any()
            else np.nan
        )

        first_row = group.iloc[0]

        rows.append({
            "Compound_ID": compound_id,
            "Final_Preferred_Compound_Name": first_row.get(
                name_col,
                np.nan
            ),
            "Final_Assigned_Group": first_row.get(
                class_col,
                np.nan
            ),
            "Measurement_Rows": int(len(group)),
            "Unique_Temperatures": int(
                curve[temperature_col].nunique()
            ),
            "Temperature_Min_K": float(
                temperature.min()
            ),
            "Temperature_Max_K": float(
                temperature.max()
            ),
            "Temperature_Span_K": float(
                temperature.max()
                - temperature.min()
            ),
            "Adjacent_Increases_Above_5pct": reversal_count,
            "Max_Adjacent_Increase_Percent": max_increase_percent,
            "Trend_Review_EDA": bool(
                reversal_count > 0
            ),
        })

    summary = pd.DataFrame(rows)

    if summary.empty:
        return summary

    return (
        summary.sort_values(
            [
                "Trend_Review_EDA",
                "Adjacent_Increases_Above_5pct",
                "Max_Adjacent_Increase_Percent",
            ],
            ascending=[
                False,
                False,
                False,
            ]
        )
        .reset_index(drop=True)
    )


def save_most_suspicious_trend_curve(
    df,
    trend_summary,
    output_path,
    compound_col="Compound_ID",
    name_col="Final_Preferred_Compound_Name",
    temperature_col="Temperature K",
    viscosity_col="Viscosity mPa.s",
):
    """
    Plot the most strongly flagged retained compound for visual inspection.
    """
    flagged = trend_summary[
        trend_summary[
            "Trend_Review_EDA"
        ]
    ].copy()

    if flagged.empty:
        return None, None, None

    row = (
        flagged.sort_values(
            [
                "Adjacent_Increases_Above_5pct",
                "Max_Adjacent_Increase_Percent",
            ],
            ascending=[
                False,
                False,
            ]
        )
        .iloc[0]
    )

    compound_id = row[
        "Compound_ID"
    ]

    compound_name = row[
        "Final_Preferred_Compound_Name"
    ]

    subset = (
        df[
            df[compound_col] == compound_id
        ][
            [temperature_col, viscosity_col]
        ]
        .dropna()
    )

    curve = (
        subset.groupby(
            temperature_col,
            as_index=False
        )[viscosity_col]
        .median()
        .sort_values(
            temperature_col
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        curve[temperature_col].astype(float),
        np.log10(
            curve[viscosity_col].astype(float)
        ),
        marker="o",
        linewidth=1.5
    )

    ax.set_title(
        f"Trend-Review Example: {compound_name} ({compound_id})"
    )
    ax.set_xlabel(
        "Temperature (K)"
    )
    ax.set_ylabel(
        "log10(Median viscosity / mPa.s)"
    )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax, compound_id


def create_outlier_screening_tables(
    df,
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
    compound_col="Compound_ID",
    name_col="Final_Preferred_Compound_Name",
):
    """
    Exploratory 1.5*IQR screening for temperature and log10 viscosity.

    Flags are descriptive only and are not automatic deletion rules.
    """
    rows = []

    work = df.copy()

    for column, label in [
        (
            temperature_col,
            "Temperature"
        ),
        (
            target_col,
            "log10_Viscosity"
        ),
    ]:
        values = pd.to_numeric(
            work[column],
            errors="coerce"
        )

        q1 = float(
            values.quantile(
                0.25
            )
        )

        q3 = float(
            values.quantile(
                0.75
            )
        )

        iqr = (
            q3 - q1
        )

        lower = (
            q1
            - 1.5 * iqr
        )

        upper = (
            q3
            + 1.5 * iqr
        )

        mask = (
            (values < lower)
            | (values > upper)
        )

        rows.append({
            "Variable": label,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower_1p5IQR_Bound": lower,
            "Upper_1p5IQR_Bound": upper,
            "Flagged_Measurement_Rows": int(
                mask.sum()
            ),
            "Flagged_Percent": float(
                100.0
                * mask.sum()
                / len(work)
            ),
        })

        work[
            f"EDA_Outlier_{label}"
        ] = mask

    detail_columns = [
        column
        for column in [
            compound_col,
            name_col,
            temperature_col,
            "Viscosity mPa.s",
            target_col,
            "EDA_Outlier_Temperature",
            "EDA_Outlier_log10_Viscosity",
        ]
        if column in work.columns
    ]

    detail = (
        work.loc[
            work[
                [
                    "EDA_Outlier_Temperature",
                    "EDA_Outlier_log10_Viscosity",
                ]
            ].any(axis=1),
            detail_columns
        ]
        .copy()
        .reset_index(drop=True)
    )

    return pd.DataFrame(rows), detail


def save_outlier_screening_scatter(
    df,
    outlier_detail,
    output_path,
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
):
    """
    Plot all measurements and overlay IQR-screened extremes.
    """
    fig, ax = plt.subplots(
        figsize=(8, 5.5)
    )

    ax.scatter(
        df[temperature_col].astype(float),
        df[target_col].astype(float),
        s=10,
        alpha=0.18,
        label="All retained measurements"
    )

    if not outlier_detail.empty:
        ax.scatter(
            outlier_detail[
                temperature_col
            ].astype(float),
            outlier_detail[
                target_col
            ].astype(float),
            s=20,
            alpha=0.55,
            label="1.5×IQR screening flag"
        )

    ax.set_title(
        "Exploratory Extreme-Value Screening"
    )
    ax.set_xlabel(
        "Temperature (K)"
    )
    ax.set_ylabel(
        "log10(Viscosity / mPa.s)"
    )
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax


def create_measurement_level_correlation_table(
    df,
    temperature_col="Temperature K",
    target_col="log10_Viscosity",
    pressure_col=None,
):
    """
    Correlations among measurement-level variables only.
    """
    data = pd.DataFrame({
        "Temperature_K": pd.to_numeric(
            df[temperature_col],
            errors="coerce"
        ),
        "Inverse_Temperature_1_per_K": (
            1.0 / pd.to_numeric(
                df[temperature_col],
                errors="coerce"
            )
        ),
        "log10_Viscosity": pd.to_numeric(
            df[target_col],
            errors="coerce"
        ),
    })

    if (
        pressure_col is not None
        and pressure_col in df.columns
    ):
        data[
            "Pressure"
        ] = pd.to_numeric(
            df[pressure_col],
            errors="coerce"
        )

    pearson = data.corr(
        method="pearson"
    )

    spearman = data.corr(
        method="spearman"
    )

    return data, pearson, spearman


def create_compound_level_correlation_table(
    compound_target_df,
):
    """
    Correlations among unique-compound static properties plus compound-level
    median measurement summaries.
    """
    candidate_columns = [
        "Median_Measurement_Temperature_K",
        "Median_log10_Viscosity",
        "Final_Tc_K",
        "Final_Pc_MPa",
        "Final_NBP_K",
        "Final_DeltaHvap_NBP_kJ_mol",
    ]

    available = [
        column
        for column in candidate_columns
        if column in compound_target_df.columns
    ]

    data = (
        compound_target_df[
            available
        ]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    pearson = data.corr(
        method="pearson"
    )

    spearman = data.corr(
        method="spearman"
    )

    return data, pearson, spearman


def save_correlation_matrix_plot(
    correlation_matrix,
    output_path,
    title,
):
    """
    Save a compact annotated correlation matrix without seaborn.
    """
    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    matrix = correlation_matrix.to_numpy(
        dtype=float
    )

    image = ax.imshow(
        matrix,
        vmin=-1,
        vmax=1
    )

    labels = correlation_matrix.columns.tolist()

    ax.set_xticks(
        np.arange(
            len(labels)
        )
    )

    ax.set_yticks(
        np.arange(
            len(labels)
        )
    )

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        labels
    )

    for row in range(
        matrix.shape[0]
    ):
        for column in range(
            matrix.shape[1]
        ):
            value = matrix[
                row,
                column
            ]

            if np.isfinite(
                value
            ):
                ax.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center"
                )

    ax.set_title(
        title
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation coefficient"
    )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax
