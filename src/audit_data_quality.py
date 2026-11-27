
"""
Audit data quality across the raw CSE-CIC-IDS2018 CSV files.

Processes files in chunks, excludes repeated header rows, distinguishes
missing, invalid numeric and infinite values, and saves detailed reports.
"""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")

CHUNK_SIZE = 50_000

# These columns are identifiers or metadata, not model predictors.
EXCLUDED_COLUMNS = {
    "Timestamp",
    "Label",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
}


def audit_file(file_path):
    """Audit one raw CSV file and return summary and column-level results."""
    missing = {}
    invalid = {}
    infinite = {}

    total_rows = 0
    repeated_headers = 0
    total_rows_read = 0
    feature_columns = None

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        dtype=str,
        low_memory=False,
    ):
        total_rows_read += len(chunk)

        # Identify and exclude repeated CSV header rows.
        header_mask = (
            chunk["Label"]
            .astype(str)
            .str.strip()
            .str.casefold()
            == "label"
        )

        repeated_headers += int(header_mask.sum())
        chunk = chunk.loc[~header_mask].copy()

        total_rows += len(chunk)

        if feature_columns is None:
            feature_columns = [
                column
                for column in chunk.columns
                if column not in EXCLUDED_COLUMNS
            ]

        # Count missing values across all columns.
        for column in chunk.columns:
            values = chunk[column].astype("string").str.strip()

            missing_mask = values.isna() | values.eq("")

            missing[column] = (
                missing.get(column, 0)
                + int(missing_mask.sum())
            )

        # Numeric quality checks apply only to model features.
        for column in feature_columns:
            values = chunk[column].astype("string").str.strip()

            missing_mask = values.isna() | values.eq("")

            numeric = pd.to_numeric(
                values.mask(missing_mask),
                errors="coerce",
            )

            invalid_mask = (
                numeric.isna()
                & ~missing_mask
            )

            infinite_mask = np.isinf(
                numeric.to_numpy(dtype=float, na_value=np.nan)
            )

            invalid[column] = (
                invalid.get(column, 0)
                + int(invalid_mask.sum())
            )

            infinite[column] = (
                infinite.get(column, 0)
                + int(infinite_mask.sum())
            )

    summary = {
        "File": file_path.name,
        "Rows_Read": total_rows_read,
        "Repeated_Header_Rows": repeated_headers,
        "Valid_Records": total_rows,
        "Total_Columns": len(missing),
        "Model_Feature_Columns": len(feature_columns or []),
    }

    details = []

    for column in missing:
        is_feature = column in (feature_columns or [])

        details.append({
            "File": file_path.name,
            "Column": column,
            "Column_Type": (
                "Model feature" if is_feature
                else "Metadata/identifier"
            ),
            "Missing_Values": missing[column],
            "Invalid_Numeric_Values": (
                invalid.get(column, 0) if is_feature else 0
            ),
            "Infinite_Values": (
                infinite.get(column, 0) if is_feature else 0
            ),
        })

    return summary, details


def audit_data_quality():
    """Audit all raw CSV files and save consolidated CSV reports."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {DATA_DIR}"
        )

    files = sorted(DATA_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No raw CSV files found in {DATA_DIR}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_details = []

    print("\nCSE-CIC-IDS2018 DATA QUALITY AUDIT")
    print("=" * 80)

    for file_path in files:
        print(f"\nAuditing: {file_path.name}")

        summary, details = audit_file(file_path)

        summaries.append(summary)
        all_details.extend(details)

        print(f"Valid records: {summary['Valid_Records']:,}")
        print(
            f"Repeated headers: "
            f"{summary['Repeated_Header_Rows']:,}"
        )

    summary_df = pd.DataFrame(summaries)
    details_df = pd.DataFrame(all_details)

    summary_path = RESULTS_DIR / "data_quality_summary.csv"
    details_path = RESULTS_DIR / "data_quality_details.csv"

    summary_df.to_csv(summary_path, index=False)
    details_df.to_csv(details_path, index=False)

    print("\nAUDIT SUMMARY")
    print("=" * 80)
    print(summary_df.to_string(index=False))

    print("\nNON-ZERO DATA QUALITY ISSUES")
    print("=" * 80)

    issue_columns = [
        "Missing_Values",
        "Invalid_Numeric_Values",
        "Infinite_Values",
    ]

    issues = details_df[
        (details_df[issue_columns] > 0).any(axis=1)
    ]

    if issues.empty:
        print("No data quality issues found.")
    else:
        print(issues.to_string(index=False))

    print("\nSAVED REPORTS")
    print("=" * 80)
    print(summary_path)
    print(details_path)


if __name__ == "__main__":
    audit_data_quality()
