from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


TARGET_VARIABLES = [
    "vessel_name",
    "imo_no",
    "type",
    "flag",
    "year_built",
    "dwt",
    "total_capacity",
    "loa",
    "beam",
    "depth",
    "design_draft",
    "international_grt",
    "international_nrt",
    "tpc",
    "main_engine_type",
    "m_e_power",
    "main_engine_power_output",
    "a_e_power",
    "a_e_power_total",
    "shaftgenerator",
    "speed_eco",
    "speed_mss",
    "service_speed",
    "eco_speed_at_83_rpm",
    "consumption_eco",
    "consumption_mss",
    "propeller",
    "rudder",
    "bow_thruster",
]

CATEGORICAL_VARIABLES = [
    "vessel_name",
    "type",
    "flag",
    "main_engine_type",
    "shaftgenerator",
    "propeller",
    "rudder",
    "bow_thruster",
]

SCATTER_PAIRS = [
    ("dwt", "consumption_eco"),
    ("service_speed", "consumption_eco"),
    ("main_engine_power_output", "consumption_eco"),
    ("design_draft", "consumption_eco"),
]


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load an Excel or CSV file and normalize the column names."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    try:
        suffix = file_path.suffix.lower()
        if suffix in {".xlsx", ".xls"}:
            data = pd.read_excel(file_path)
        elif suffix == ".csv":
            data = pd.read_csv(file_path)
        else:
            try:
                data = pd.read_excel(file_path)
            except Exception:
                data = pd.read_csv(file_path)
    except Exception as exc:  # pragma: no cover - defensive.
        raise RuntimeError(f"Failed to read dataset file: {exc}") from exc

    data.columns = [str(column).strip() for column in data.columns]
    return data


def ensure_output_folder(base_dir: Path) -> Path:
    """Create the output folder for figures if it does not exist."""
    output_dir = base_dir / "EDA_Output"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def verify_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Keep only the required variables and verify the schema."""
    missing = [column for column in TARGET_VARIABLES if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required variables: {missing}")

    extra = [column for column in data.columns if column not in TARGET_VARIABLES]
    if extra:
        print("Additional columns found and excluded:", extra)

    return data[TARGET_VARIABLES].copy()


def standardize_data_types(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Convert numeric columns to numeric dtype and categorical columns to strings."""
    numeric_columns = [column for column in data.columns if column not in CATEGORICAL_VARIABLES]
    categorical_columns = [column for column in data.columns if column in CATEGORICAL_VARIABLES]

    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    for column in categorical_columns:
        data[column] = data[column].astype("string").str.strip()

    if "year_built" in data.columns:
        data["year_built"] = pd.to_numeric(data["year_built"], errors="coerce").astype("Int64")

    return data, numeric_columns, categorical_columns


def display_dataset_overview(data: pd.DataFrame) -> None:
    """Print the core dataset overview requested in the assignment."""
    print("\nDATASET OVERVIEW")
    print("-" * 80)
    print(f"Dataset shape: {data.shape}")
    print(f"Number of rows: {data.shape[0]}")
    print(f"Number of columns: {data.shape[1]}")
    print("\nFirst 5 rows:")
    print(data.head().to_string(index=False))
    print("\nLast 5 rows:")
    print(data.tail().to_string(index=False))
    print("\nColumn names:")
    print(list(data.columns))
    print("\nData types:")
    print(data.dtypes.astype(str).to_string())
    print("\nMemory usage (bytes):")
    print(data.memory_usage(deep=True).to_string())


def build_variable_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Generate a summary table for each variable."""
    summary = pd.DataFrame({
        "Variable name": data.columns,
        "Data type": data.dtypes.astype(str).values,
        "Non-null values": data.notna().sum().values,
        "Missing values": data.isna().sum().values,
        "Missing %": (data.isna().mean().values * 100).round(2),
        "Unique values": data.nunique(dropna=True).values,
    })
    return summary


def build_descriptive_statistics(data: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """Calculate descriptive statistics for numerical columns."""
    rows = []
    for column in numeric_columns:
        series = data[column].dropna()
        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q2 = series.quantile(0.50)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        rows.append({
            "Variable": column,
            "Count": series.count(),
            "Mean": series.mean(),
            "Median": series.median(),
            "Standard Deviation": series.std(),
            "Variance": series.var(),
            "Minimum": series.min(),
            "Maximum": series.max(),
            "Range": series.max() - series.min(),
            "25th Percentile": q1,
            "50th Percentile": q2,
            "75th Percentile": q3,
            "IQR": iqr,
        })

    return pd.DataFrame(rows)


def classify_skewness(value: float) -> str:
    """Classify skewness into an interpretable category."""
    if pd.isna(value):
        return "Undefined"
    if abs(value) <= 0.5:
        return "Approximately symmetric"
    if 0.5 < value <= 1.0:
        return "Positively skewed"
    if -1.0 <= value < -0.5:
        return "Negatively skewed"
    return "Highly skewed"


def build_skewness_kurtosis(data: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """Compute skewness and kurtosis for each numeric variable."""
    rows = []
    for column in numeric_columns:
        series = data[column].dropna()
        if series.empty:
            continue

        skewness = stats.skew(series, bias=False, nan_policy="omit")
        kurtosis = stats.kurtosis(series, bias=False, nan_policy="omit")
        rows.append({
            "Variable": column,
            "Skewness": skewness,
            "Kurtosis": kurtosis,
            "Skewness Class": classify_skewness(skewness),
        })

    return pd.DataFrame(rows)


def build_frequency_table(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Create counts and percentages for a categorical variable."""
    counts = data[column].astype("string").fillna("Missing").value_counts(dropna=False)
    percentages = (counts / len(data) * 100).round(2)
    return pd.DataFrame({
        column: counts.index,
        "Frequency": counts.values,
        "Percentage": percentages.values,
    })


def duplicate_analysis(data: pd.DataFrame) -> dict[str, int]:
    """Detect duplicate rows and duplicate business keys."""
    duplicate_rows = int(data.duplicated().sum())
    duplicate_imo = int(data.duplicated(subset=["imo_no"]).sum()) if "imo_no" in data.columns else 0
    duplicate_name = int(data.duplicated(subset=["vessel_name"]).sum()) if "vessel_name" in data.columns else 0
    return {
        "duplicate_rows": duplicate_rows,
        "duplicate_imo": duplicate_imo,
        "duplicate_name": duplicate_name,
    }


def build_missing_values_table(data: pd.DataFrame) -> pd.DataFrame:
    """Build a missing-value table sorted by missing percentage."""
    missing = pd.DataFrame({
        "Variable": data.columns,
        "Missing Count": data.isna().sum().values,
        "Missing Percentage": (data.isna().mean().values * 100).round(2),
    })
    return missing.sort_values(["Missing Percentage", "Missing Count"], ascending=False).reset_index(drop=True)


def detect_outliers_iqr(data: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """Detect outliers using the IQR method."""
    rows = []
    for column in numeric_columns:
        series = data[column].dropna()
        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_count = int(((data[column] < lower_bound) | (data[column] > upper_bound)).sum())
        rows.append({
            "Variable name": column,
            "Number of outliers": outlier_count,
            "Percentage of outliers": round(outlier_count / len(data) * 100, 2),
        })

    return pd.DataFrame(rows)


def save_excel_outputs(output_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Save all tabular outputs to Excel files."""
    for file_name, table in tables.items():
        file_path = output_dir / file_name
        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
            table.to_excel(writer, index=False)


def save_figure(fig: plt.Figure, output_dir: Path, file_name: str) -> None:
    """Save a matplotlib figure as a high-resolution PNG."""
    fig.tight_layout()
    fig.savefig(output_dir / file_name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_histograms(data: pd.DataFrame, numeric_columns: list[str], output_dir: Path) -> None:
    """Create histograms for all numerical variables."""
    for column in numeric_columns:
        series = data[column].dropna()
        if series.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(series, bins=min(10, max(3, len(series) // 4)), color="#1f77b4", edgecolor="white")
        ax.set_title(f"Histogram of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        save_figure(fig, output_dir, f"histogram_{column}.png")


def generate_boxplots(data: pd.DataFrame, numeric_columns: list[str], output_dir: Path) -> None:
    """Create boxplots for all numerical variables."""
    for column in numeric_columns:
        series = data[column].dropna()
        if series.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.boxplot(series, vert=False)
        ax.set_title(f"Boxplot of {column}")
        ax.set_xlabel(column)
        save_figure(fig, output_dir, f"boxplot_{column}.png")


def generate_count_plots(data: pd.DataFrame, categorical_columns: list[str], output_dir: Path) -> None:
    """Create count plots for all categorical variables."""
    for column in categorical_columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        order = data[column].astype("string").fillna("Missing").value_counts().index
        sns.countplot(x=data[column].astype("string").fillna("Missing"), order=order, ax=ax, color="#2ca02c")
        ax.set_title(f"Count Plot of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=45)
        save_figure(fig, output_dir, f"countplot_{column}.png")


def generate_correlation_heatmap(data: pd.DataFrame, numeric_columns: list[str], output_dir: Path) -> pd.DataFrame:
    """Create a correlation heatmap for numerical variables."""
    corr = data[numeric_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap of Numerical Variables")
    save_figure(fig, output_dir, "correlation_heatmap.png")
    return corr


def generate_scatter_plots(data: pd.DataFrame, output_dir: Path) -> None:
    """Create the required scatter plots."""
    for x_column, y_column in SCATTER_PAIRS:
        if x_column not in data.columns or y_column not in data.columns:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=data, x=x_column, y=y_column, ax=ax, color="#9467bd")
        ax.set_title(f"{x_column.replace('_', ' ').title()} vs {y_column.replace('_', ' ').title()}")
        ax.set_xlabel(x_column.replace("_", " ").title())
        ax.set_ylabel(y_column.replace("_", " ").title())
        save_figure(fig, output_dir, f"scatter_{x_column}_vs_{y_column}.png")


def summarize_correlations(corr: pd.DataFrame) -> tuple[str, float, str, float]:
    """Identify strongest positive and negative correlations."""
    corr_no_diag = corr.copy()
    np.fill_diagonal(corr_no_diag.values, np.nan)
    stacked = corr_no_diag.stack(dropna=True)
    if stacked.empty:
        return "N/A", math.nan, "N/A", math.nan

    strongest_positive = stacked.idxmax()
    strongest_negative = stacked.idxmin()
    return (
        f"{strongest_positive[0]} and {strongest_positive[1]}",
        float(stacked.max()),
        f"{strongest_negative[0]} and {strongest_negative[1]}",
        float(stacked.min()),
    )


def print_final_summary(
    data: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    missing_table: pd.DataFrame,
    duplicate_info: dict[str, int],
    skewness_table: pd.DataFrame,
    outlier_table: pd.DataFrame,
    corr: pd.DataFrame,
) -> None:
    """Display a final summary report to the console."""
    strongest_pos_name, strongest_pos_value, strongest_neg_name, strongest_neg_value = summarize_correlations(corr)
    skew_valid = skewness_table.dropna(subset=["Skewness"])
    highest_skew_var = "N/A"
    highest_skew_value = math.nan
    if not skew_valid.empty:
        skew_idx = skew_valid["Skewness"].abs().idxmax()
        highest_skew_var = str(skew_valid.loc[skew_idx, "Variable"])
        highest_skew_value = float(skew_valid.loc[skew_idx, "Skewness"]) 

    outlier_valid = outlier_table.dropna(subset=["Number of outliers"])
    most_outliers_var = "N/A"
    most_outliers_value = 0
    if not outlier_valid.empty:
        outlier_idx = outlier_valid["Number of outliers"].idxmax()
        most_outliers_var = str(outlier_valid.loc[outlier_idx, "Variable name"])
        most_outliers_value = int(outlier_valid.loc[outlier_idx, "Number of outliers"])

    print("\nFINAL SUMMARY REPORT")
    print("-" * 80)
    print(f"Number of observations: {len(data)}")
    print(f"Number of variables: {len(data.columns)}")
    print(f"Numerical variables: {numeric_columns}")
    print(f"Categorical variables: {categorical_columns}")
    print(f"Total missing values: {int(data.isna().sum().sum())}")
    print(f"Total duplicate rows: {duplicate_info['duplicate_rows']}")
    print(f"Variable with the highest skewness: {highest_skew_var} ({highest_skew_value:.4f})")
    print(f"Variable with the most outliers: {most_outliers_var} ({most_outliers_value})")
    print(f"Strongest positive correlation: {strongest_pos_name} ({strongest_pos_value:.4f})")
    print(f"Strongest negative correlation: {strongest_neg_name} ({strongest_neg_value:.4f})")
    print(f"Missing-value rows in summary table: {len(missing_table)}")


def main() -> int:
    """Run the full descriptive analysis workflow."""
    base_dir = Path(__file__).resolve().parent
    default_input = base_dir / "cleaned_vessel_dataset.csv"
    output_dir = ensure_output_folder(base_dir)

    try:
        input_path_text = input(
            f"Enter the dataset file path (Excel or CSV) [{base_dir / 'cleaned_vessel_dataset.csv'}]: "
        ).strip()
        input_path = Path(input_path_text) if input_path_text else base_dir / "cleaned_vessel_dataset.csv"

        data = load_dataset(input_path)
        data = verify_variables(data)
        data, numeric_columns, categorical_columns = standardize_data_types(data)

        display_dataset_overview(data)

        variable_summary = build_variable_summary(data)
        descriptive_stats = build_descriptive_statistics(data, numeric_columns)
        skewness_table = build_skewness_kurtosis(data, numeric_columns)
        missing_table = build_missing_values_table(data)
        duplicate_info = duplicate_analysis(data)
        outlier_table = detect_outliers_iqr(data, numeric_columns)

        frequency_tables = {
            column: build_frequency_table(data, column)
            for column in CATEGORICAL_VARIABLES
        }

        corr = data[numeric_columns].corr(numeric_only=True)

        save_excel_outputs(
            base_dir,
            {
                "descriptive_statistics.xlsx": descriptive_stats,
                "variable_summary.xlsx": variable_summary,
                "missing_values.xlsx": missing_table,
                "skewness_kurtosis.xlsx": skewness_table,
                "outlier_summary.xlsx": outlier_table,
            },
        )

        frequency_path = base_dir / "frequency_tables.xlsx"
        with pd.ExcelWriter(frequency_path, engine="openpyxl") as writer:
            for column, table in frequency_tables.items():
                sheet_name = column[:31]
                table.to_excel(writer, sheet_name=sheet_name, index=False)

        generate_histograms(data, numeric_columns, output_dir)
        generate_boxplots(data, numeric_columns, output_dir)
        generate_count_plots(data, CATEGORICAL_VARIABLES, output_dir)
        generate_correlation_heatmap(data, numeric_columns, output_dir)
        generate_scatter_plots(data, output_dir)

        print_final_summary(
            data=data,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
            missing_table=missing_table,
            duplicate_info=duplicate_info,
            skewness_table=skewness_table,
            outlier_table=outlier_table,
            corr=corr,
        )

        print("\nSaved files:")
        print(f"- {base_dir / 'descriptive_statistics.xlsx'}")
        print(f"- {base_dir / 'variable_summary.xlsx'}")
        print(f"- {base_dir / 'frequency_tables.xlsx'}")
        print(f"- {base_dir / 'missing_values.xlsx'}")
        print(f"- {base_dir / 'skewness_kurtosis.xlsx'}")
        print(f"- {base_dir / 'outlier_summary.xlsx'}")
        print(f"- {output_dir}")
        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
