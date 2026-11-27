
from pathlib import Path
from collections import Counter
from datetime import datetime
import re

import pandas as pd


def audit_attack_categories():
    """Compare original attack-category counts across training and validation days."""

    raw_dir = Path("data/raw")
    results_dir = Path("results")

    results_dir.mkdir(parents=True, exist_ok=True)

    output_file = results_dir / "attack_label_distribution_by_file.csv"
    summary_file = results_dir / "attack_label_distribution_summary.csv"

    training_dates = {
        "14-02-2018",
        "15-02-2018",
        "16-02-2018",
        "20-02-2018",
        "21-02-2018",
        "22-02-2018",
        "23-02-2018",
    }

    validation_dates = {"28-02-2018"}

    files = sorted(raw_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError("No CSV files found in data/raw/")

    file_results = []

    for file in files:

        # Extract capture date from filename
        match = re.search(r"(\d{2}-\d{2}-\d{4})", file.name)

        if not match:
            print(f"Skipping file with unrecognised date: {file.name}")
            continue

        capture_date = match.group(1)

        if capture_date in training_dates:
            period = "Training"

        elif capture_date in validation_dates:
            period = "Validation"

        else:
            print(f"Skipping file outside this audit: {file.name}")
            continue

        print(f"\nProcessing: {file.name}")
        print(f"Period: {period}")

        label_counts = Counter()

        # Read only the Label column to reduce memory usage
        for chunk in pd.read_csv(
            file,
            usecols=["Label"],
            dtype={"Label": "string"},
            chunksize=500_000
        ):

            labels = chunk["Label"].dropna().str.strip()

            # Remove repeated CSV header rows
            labels = labels[labels.str.lower() != "label"]

            # Preserve original spelling while normalising case and whitespace
            counts = labels.value_counts()

            for original_label, count in counts.items():

                normalised_label = original_label.lower().strip()

                label_counts[
                    (original_label, normalised_label)
                ] += int(count)

        total_records = sum(label_counts.values())

        print(f"Valid records: {total_records:,}")

        for (original_label, normalised_label), count in label_counts.items():

            file_results.append({
                "Period": period,
                "Capture_Date": capture_date,
                "File": file.name,
                "Original_Label": original_label,
                "Normalised_Label": normalised_label,
                "Records": count
            })

    if not file_results:
        raise RuntimeError("No training or validation records were processed.")

    # Per-file report
    detailed_report = pd.DataFrame(file_results)

    detailed_report.to_csv(output_file, index=False)

    # Aggregate categories across each period
    summary = (
        detailed_report
        .groupby(["Period", "Normalised_Label"], as_index=False)["Records"]
        .sum()
    )

    summary.to_csv(summary_file, index=False)

    # Display category totals
    print("\n" + "=" * 75)
    print("ATTACK CATEGORY DISTRIBUTION")
    print("=" * 75)

    pivot = summary.pivot(
        index="Normalised_Label",
        columns="Period",
        values="Records"
    ).fillna(0).astype("int64")

    if "Training" not in pivot.columns:
        pivot["Training"] = 0

    if "Validation" not in pivot.columns:
        pivot["Validation"] = 0

    pivot["Training"] = pivot["Training"].astype("int64")
    pivot["Validation"] = pivot["Validation"].astype("int64")

    pivot["Total"] = pivot["Training"] + pivot["Validation"]

    print(
        pivot.sort_values("Total", ascending=False).to_string()
    )

    # Identify categories absent from training
    unseen_categories = pivot[
        (pivot["Training"] == 0) &
        (pivot["Validation"] > 0)
    ]

    print("\n" + "=" * 75)
    print("ATTACK CATEGORIES PRESENT IN VALIDATION BUT ABSENT FROM TRAINING")
    print("=" * 75)

    if unseen_categories.empty:
        print("No completely unseen categories found.")

    else:
        print(unseen_categories.to_string())

    print("\nAUDIT COMPLETED")
    print(f"Detailed report: {output_file}")
    print(f"Summary report: {summary_file}")


if __name__ == "__main__":
    audit_attack_categories()
