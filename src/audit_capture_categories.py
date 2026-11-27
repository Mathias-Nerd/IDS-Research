
"""
Audit attack-category composition across the original CIC-IDS2018
capture files.

The script:
1. Reads original CSV files in chunks.
2. Counts benign and attack records by capture day.
3. Identifies attack categories absent from development training.
4. Compares training, validation, and test category composition.
5. Saves detailed CSV reports.

No model is trained or modified.
"""

from pathlib import Path
from collections import Counter

import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

CHUNK_SIZE = 100_000

CAPTURE_FILES = {
    "2018-02-14": (
        "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
        "Training",
    ),
    "2018-02-15": (
        "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
        "Training",
    ),
    "2018-02-16": (
        "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",
        "Training",
    ),
    "2018-02-20": (
        "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",
        "Training",
    ),
    "2018-02-21": (
        "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",
        "Training",
    ),
    "2018-02-22": (
        "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",
        "Training",
    ),
    "2018-02-23": (
        "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",
        "Training",
    ),
    "2018-02-28": (
        "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",
        "Validation",
    ),
    "2018-03-01": (
        "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
        "Test",
    ),
    "2018-03-02": (
        "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
        "Test",
    ),
}


# ---------------------------------------------------------------------
# Label handling
# ---------------------------------------------------------------------

def normalise_label(value):
    """Normalise a raw label for consistent category comparisons."""

    if pd.isna(value):
        return None

    label = str(value).strip().lower()

    if not label or label == "label":
        return None

    if label in {"benign", "normal"}:
        return "Benign"

    return label


# ---------------------------------------------------------------------
# Raw dataset audit
# ---------------------------------------------------------------------

def audit_capture_file(date, filename, split):
    """Count valid labels and repeated header rows in one capture file."""

    file_path = RAW_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Capture file not found: {file_path}"
        )

    print(f"\nProcessing {filename}")

    category_counts = Counter()

    total_rows = 0
    invalid_rows = 0
    repeated_headers = 0

    reader = pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        chunk.columns = [
            str(column).strip()
            for column in chunk.columns
        ]

        if "Label" not in chunk.columns:
            raise ValueError(
                f"Label column not found in {filename}"
            )

        labels = chunk["Label"]

        total_rows += len(labels)

        normalised = labels.map(normalise_label)

        repeated_headers += int(
            labels.astype(str)
            .str.strip()
            .str.lower()
            .eq("label")
            .sum()
        )

        invalid_rows += int(normalised.isna().sum())

        valid_labels = normalised.dropna()

        category_counts.update(
            valid_labels.value_counts().to_dict()
        )

        print(
            f"  Chunk {chunk_number}: "
            f"{len(chunk):,} rows processed"
        )

        del chunk, labels, normalised, valid_labels

    benign_count = category_counts.get("Benign", 0)

    attack_count = sum(
        count
        for category, count in category_counts.items()
        if category != "Benign"
    )

    valid_count = benign_count + attack_count

    print(
        f"  Valid: {valid_count:,} | "
        f"Benign: {benign_count:,} | "
        f"Attack: {attack_count:,}"
    )

    return {
        "date": date,
        "filename": filename,
        "split": split,
        "total_rows": total_rows,
        "valid_rows": valid_count,
        "invalid_rows": invalid_rows,
        "repeated_headers": repeated_headers,
        "categories": category_counts,
    }


# ---------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------

def audit_capture_categories():
    """Audit all original capture files and compare category composition."""

    print("\nCIC-IDS2018 CAPTURE CATEGORY AUDIT")
    print("=" * 75)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for date, (filename, split) in CAPTURE_FILES.items():

        result = audit_capture_file(
            date,
            filename,
            split,
        )

        results.append(result)

    # -------------------------------------------------------------
    # Build category-by-date report
    # -------------------------------------------------------------

    category_rows = []

    for result in results:

        for category, count in result["categories"].items():

            category_rows.append({
                "Capture_Date": result["date"],
                "Split": result["split"],
                "Category": category,
                "Records": count,
            })

    category_report = pd.DataFrame(category_rows)

    category_report.to_csv(
        RESULTS_DIR / "capture_category_counts.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Build daily summary
    # -------------------------------------------------------------

    daily_rows = []

    for result in results:

        categories = result["categories"]

        benign = categories.get("Benign", 0)

        attacks = sum(
            count
            for category, count in categories.items()
            if category != "Benign"
        )

        daily_rows.append({
            "Capture_Date": result["date"],
            "Split": result["split"],
            "Total_Rows": result["total_rows"],
            "Valid_Rows": result["valid_rows"],
            "Benign": benign,
            "Attack": attacks,
            "Attack_Categories": sum(
                1 for category in categories
                if category != "Benign"
            ),
            "Repeated_Headers": result["repeated_headers"],
            "Invalid_Rows": result["invalid_rows"],
        })

    daily_report = pd.DataFrame(daily_rows)

    daily_report.to_csv(
        RESULTS_DIR / "capture_daily_summary.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Compare categories by experimental split
    # -------------------------------------------------------------

    split_categories = {
        "Training": set(),
        "Validation": set(),
        "Test": set(),
    }

    split_counts = {
        "Training": Counter(),
        "Validation": Counter(),
        "Test": Counter(),
    }

    for result in results:

        split = result["split"]

        for category, count in result["categories"].items():

            if category == "Benign":
                continue

            split_categories[split].add(category)
            split_counts[split][category] += count

    all_categories = sorted(
        set().union(*split_categories.values())
    )

    comparison_rows = []

    for category in all_categories:

        training_count = split_counts["Training"].get(
            category, 0
        )

        validation_count = split_counts["Validation"].get(
            category, 0
        )

        test_count = split_counts["Test"].get(
            category, 0
        )

        comparison_rows.append({
            "Attack_Category": category,
            "Training_Records": training_count,
            "Validation_Records": validation_count,
            "Test_Records": test_count,
            "Present_In_Training": training_count > 0,
            "Present_In_Validation": validation_count > 0,
            "Present_In_Test": test_count > 0,
            "Unseen_In_Training_Test_Category": (
                test_count > 0 and training_count == 0
            ),
        })

    comparison_report = pd.DataFrame(comparison_rows)

    comparison_report.to_csv(
        RESULTS_DIR / "capture_category_comparison.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Print reports
    # -------------------------------------------------------------

    print("\nDAILY CAPTURE SUMMARY")
    print("=" * 75)

    print(
        daily_report.to_string(index=False)
    )

    print("\nATTACK CATEGORY COMPARISON")
    print("=" * 75)

    print(
        comparison_report.to_string(index=False)
    )

    print("\nCATEGORY TOTALS BY SPLIT")
    print("=" * 75)

    for split in ["Training", "Validation", "Test"]:

        print(f"\n{split.upper()}")

        for category, count in sorted(
            split_counts[split].items()
        ):
            print(f"{category:<30} {count:>12,}")

        print(
            f"Distinct attack categories: "
            f"{len(split_categories[split])}"
        )

    unseen_test_categories = (
        split_categories["Test"]
        - split_categories["Training"]
    )

    print("\nUNSEEN TEST ATTACK CATEGORIES")
    print("=" * 75)

    if unseen_test_categories:
        for category in sorted(unseen_test_categories):
            print(
                f"{category}: "
                f"{split_counts['Test'][category]:,} records"
            )
    else:
        print("None")

    print("\nREPORTS SAVED")
    print(
        RESULTS_DIR / "capture_category_counts.csv"
    )
    print(
        RESULTS_DIR / "capture_daily_summary.csv"
    )
    print(
        RESULTS_DIR / "capture_category_comparison.csv"
    )

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    audit_capture_categories()
