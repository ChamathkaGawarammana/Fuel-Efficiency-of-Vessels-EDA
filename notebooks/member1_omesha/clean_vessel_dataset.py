from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import re

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "Data Set - Group project.xlsx"
OUTPUT_FILE = BASE_DIR / "cleaned_vessel_dataset.csv"
REPORT_FILE = BASE_DIR / "cleaned_vessel_dataset_report.txt"


REQUESTED_FIELDS = OrderedDict(
    [
        ("Vessel Name", ["Vessel Name"]),
        ("IMO NO", ["IMO NO"]),
        ("TYPE", ["TYPE"]),
        ("Flag", ["Flag"]),
        ("Year Built", ["Year Built"]),
        ("DWT", ["DWT"]),
        ("Total Capacity", ["Total Capacity"]),
        ("LOA", ["LOA"]),
        ("Beam", ["Beam"]),
        ("DEPTH", ["DEPTH"]),
        ("Design Draft", ["design draft", "Design Draft"]),
        ("International GRT", ["International GRT"]),
        ("International NRT", ["International NRT"]),
        ("TPC", ["TPC"]),
        ("Main Engine Type", ["MAIN ENGINE TYPE", "TYPE OF MAIN ENGINE", "Main Engine"]),
        ("M/E Power", ["M/E Power"]),
        ("Main Engine Power Output", ["MAIN ENGINE POWER OUTPUT", "Main Engine Power Output"]),
        ("A/E Power", ["A/E Power"]),
        ("A/E Power Total", ["A/E Power Total"]),
        ("Shaftgenerator", ["Shaftgenerator"]),
        ("Consumption ECO", ["Consumption ECO"]),
        ("Consumption MSS", ["Consumption MSS"]),
        ("Speed ECO", ["Speed ECO"]),
        ("Speed MSS", ["Speed MSS"]),
        ("Service Speed", ["Service Speed", "SERVICE SPEED"]),
        ("ECO Speed at 83 RPM", ["ECO SPEED AT 83 RPM", "ECO Speed at 83 RPM"]),
        ("Propeller", ["Propeller", "PROPELLER"]),
        ("Bow Thruster", ["Bow Thruster", "Bow thruster", "BOW THRUSTER"]),
        ("Rudder", ["Rudder", "RUDDER"]),
    ]
)

TEXT_COLUMNS = {
    "Vessel Name",
    "IMO NO",
    "TYPE",
    "Flag",
    "Main Engine Type",
    "Propeller",
    "Bow Thruster",
    "Rudder",
}


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def snake_case(value: str) -> str:
    value = normalize_name(value)
    value = re.sub(r"\s+", "_", value)
    return value.strip("_")


def select_source_column(columns: list[str], aliases: list[str]) -> str | None:
    normalized_to_originals: dict[str, list[str]] = {}
    for column in columns:
        normalized_to_originals.setdefault(normalize_name(column), []).append(column)

    for alias in aliases:
        alias_key = normalize_name(alias)
        if alias_key in normalized_to_originals:
            return normalized_to_originals[alias_key][0]
    return None


def clean_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NaN": pd.NA})
    cleaned = cleaned.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"\(([^")]*)\)", r"-\1", regex=True)
    cleaned = cleaned.str.replace(r"[^0-9eE\.\-\+]+", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def infer_and_convert_numeric(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    converted_columns: list[str] = []
    for column in frame.columns:
        if column in TEXT_COLUMNS:
            continue

        numeric_candidate = clean_numeric_series(frame[column])
        non_null_before = int(frame[column].notna().sum())
        numeric_non_null = int(numeric_candidate.notna().sum())

        if non_null_before > 0 and numeric_non_null > 0 and numeric_non_null / non_null_before >= 0.6:
            frame[column] = numeric_candidate
            converted_columns.append(column)

    return frame, converted_columns


def fill_missing_values(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int], dict[str, float]]:
    missing_before = frame.isna().sum().to_dict()
    missing_percentage = ((frame.isna().sum() / len(frame)) * 100).round(2).to_dict()

    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            median_value = frame[column].median()
            if pd.notna(median_value):
                frame[column] = frame[column].fillna(median_value)
        else:
            non_null_values = frame[column].dropna()
            if not non_null_values.empty:
                mode_value = non_null_values.value_counts().idxmax()
                frame[column] = frame[column].fillna(mode_value)

    return frame, missing_before, missing_percentage


def remove_exact_duplicate_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    duplicate_mask = frame.T.duplicated()
    removed_count = int(duplicate_mask.sum())
    return frame.loc[:, ~duplicate_mask].copy(), removed_count


def detect_iqr_outliers(frame: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict[str, int], int]:
    per_column_counts: dict[str, int] = {}

    for column in columns:
        if column not in frame.columns or not pd.api.types.is_numeric_dtype(frame[column]):
            continue

        q1 = frame[column].quantile(0.25)
        q3 = frame[column].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            per_column_counts[column] = 0
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (frame[column] < lower_bound) | (frame[column] > upper_bound)
        per_column_counts[column] = int(outlier_mask.sum())

    return frame.copy(), per_column_counts, int(sum(per_column_counts.values()))


def write_csv_safely(frame: pd.DataFrame, target_path: Path) -> Path:
    temp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    fallback_path = target_path.with_name(f"{target_path.stem}_new{target_path.suffix}")

    frame.to_csv(temp_path, index=False, encoding="utf-8-sig")

    try:
        os.replace(temp_path, target_path)
        return target_path
    except PermissionError:
        temp_path.replace(fallback_path)
        return fallback_path


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    raw_df = pd.read_excel(INPUT_FILE)
    original_rows, original_columns = raw_df.shape
    original_missing = int(raw_df.isna().sum().sum())
    original_duplicate_rows = int(raw_df.duplicated().sum())

    raw_df, removed_duplicate_columns = remove_exact_duplicate_columns(raw_df)

    selected = pd.DataFrame(index=raw_df.index)
    missing_requested_fields: list[str] = []

    for canonical_name, aliases in REQUESTED_FIELDS.items():
        source_column = select_source_column(list(raw_df.columns), aliases)
        if source_column is None:
            selected[canonical_name] = pd.NA
            missing_requested_fields.append(canonical_name)
        else:
            selected[canonical_name] = raw_df[source_column]

    selected, converted_numeric_columns = infer_and_convert_numeric(selected)
    missing_counts_before_fill = selected.isna().sum().to_dict()
    missing_percentages = ((selected.isna().sum() / len(selected)) * 100).round(2).to_dict()
    selected, _, _ = fill_missing_values(selected)

    removed_duplicate_rows_after_selection = int(selected.duplicated().sum())
    selected = selected.drop_duplicates().reset_index(drop=True)

    selected.columns = [snake_case(column) for column in selected.columns]

    outlier_columns = [
        column
        for column in [
            "fuel_consumption_eco",
            "fuel_consumption_mss",
            "speed_eco",
            "speed_mss",
            "service_speed",
            "eco_speed_at_83_rpm",
            "m_e_power",
            "main_engine_power_output",
            "a_e_power",
            "a_e_power_total",
            "dwt",
            "design_draft",
        ]
        if column in selected.columns
    ]

    cleaned_df, outlier_counts, outlier_rows_detected = detect_iqr_outliers(selected, outlier_columns)

    final_rows, final_columns = cleaned_df.shape
    written_output = write_csv_safely(cleaned_df, OUTPUT_FILE)

    final_variables = list(cleaned_df.columns)
    removed_columns_total = original_columns - len(final_variables)
    missing_handled_total = int(sum(missing_counts_before_fill.values()))

    report_lines = [
        "Vessel dataset cleaning report",
        f"Original dataset size: {original_rows} rows x {original_columns} columns",
        f"Original missing values: {original_missing}",
        f"Original duplicate rows: {original_duplicate_rows}",
        f"Removed duplicate columns: {removed_duplicate_columns}",
        f"Removed columns count: {removed_columns_total}",
        f"Missing values handled: {missing_handled_total}",
        f"Rows removed as duplicates after selection: {removed_duplicate_rows_after_selection}",
        f"Rows flagged as IQR outliers: {outlier_rows_detected}",
        f"Final dataset size: {final_rows} rows x {final_columns} columns",
        f"Converted numeric columns: {converted_numeric_columns}",
        f"Outlier counts by column: {outlier_counts}",
        f"Missing requested fields: {missing_requested_fields}",
        f"Final variables list: {final_variables}",
    ]

    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")

    print("Original dataset size:", f"{original_rows} rows x {original_columns} columns")
    print("Original missing values:", original_missing)
    print("Original duplicate rows:", original_duplicate_rows)
    print("Removed duplicate columns:", removed_duplicate_columns)
    print("Removed columns count:", removed_columns_total)
    print("Missing values handled:", missing_handled_total)
    print("Missing value percentage by column:")
    for column, percentage in sorted(missing_percentages.items(), key=lambda item: item[1], reverse=True):
        print(f"  {column}: {percentage:.2f}%")
    print("Rows removed as duplicates after selection:", removed_duplicate_rows_after_selection)
    print("Rows flagged as IQR outliers:", outlier_rows_detected)
    print("Outlier counts by column:", outlier_counts)
    print("Final dataset size:", f"{final_rows} rows x {final_columns} columns")
    print("Final cleaned file:", written_output)
    print("Report file:", REPORT_FILE)
    print("Final variables list:", final_variables)


if __name__ == "__main__":
    main()
