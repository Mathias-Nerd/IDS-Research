
"""
Create a separate capture-day temporal experiment split.

Training:
    14, 15, 16, 20, 21 and 22 February 2018.

Validation:
    23 February 2018.

The original raw files are read in chunks. Existing models and
original dataset splits are not modified.

Features are aligned with the existing original_features.pkl.
Attack_Category and Capture_Date are retained as metadata.
"""

import gzip
from collections import defaultdict
from pathlib import Path

import joblib
import pandas as pd


RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/temporal_experiment")
MODEL_DIR = Path("models")

CHUNK_SIZE = 50_000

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
        "Validation",
    ),
}


def normalise_label(value):
    """Standardise attack labels and discard repeated CSV headers."""
    label = str(value).strip().lower()

    if label in {"", "nan", "label"}:
        return None

    if label in {"benign", "normal"}:
        return "Benign"

    return label


def prepare_output_chunk(chunk, original_features, capture_date):
    """Prepare numeric features and binary labels for one raw-data chunk."""
    chunk.columns = chunk.columns.str.strip()

    if "Label" not in chunk.columns:
        raise ValueError("Raw dataset does not contain a Label column.")

    categories = chunk["Label"].map(normalise_label)

    valid_mask = categories.notna()

    if not valid_mask.any():
        return None

    valid_chunk = chunk.loc[valid_mask]
    categories = categories.loc[valid_mask]

    features = valid_chunk.reindex(columns=original_features)

    for column in original_features:
        features[column] = pd.to_numeric(
            features[column],
            errors="coerce",
        )

    features = features.replace(
        [float("inf"), float("-inf")],
        float("nan"),
    )

    output = features.copy()

    output["Label"] = (
        categories != "Benign"
    ).astype("int8").to_numpy()

    output["Attack_Category"] = categories.to_numpy()
    output["Capture_Date"] = capture_date

    return output


def write_compressed_chunk(output, file_path):
    """Append one prepared chunk to a gzip-compressed CSV file."""
    file_exists = file_path.exists()

    with gzip.open(
        file_path,
        mode="at",
        encoding="utf-8",
        newline="",
    ) as output_file:
        output.to_csv(
            output_file,
            index=False,
            header=not file_exists,
        )


def create_temporal_split():
    """Build the separate training and temporal validation datasets."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_path = MODEL_DIR / "original_features.pkl"

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature definition not found: {feature_path}"
        )

    original_features = list(joblib.load(feature_path))

    train_path = OUTPUT_DIR / "temporal_train.csv.gz"
    validation_path = OUTPUT_DIR / "temporal_validation.csv.gz"

    # Remove only previous outputs from this experiment.
    for path in [train_path, validation_path]:
        if path.exists():
            path.unlink()

    category_counts = defaultdict(int)
    daily_counts = defaultdict(int)

    print("\nTEMPORAL EXPERIMENT DATASET CREATION")
    print("=" * 75)
    print(f"Original numeric features: {len(original_features)}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    for capture_date, (filename, split) in CAPTURE_FILES.items():
        file_path = RAW_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Capture file not found: {file_path}"
            )

        output_path = (
            train_path if split == "Training" else validation_path
        )

        print(f"\nProcessing {capture_date}: {filename}")
        chunk_number = 0

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            chunk_number += 1

            prepared = prepare_output_chunk(
                chunk,
                original_features,
                capture_date,
            )

            if prepared is None:
                continue

            write_compressed_chunk(prepared, output_path)

            counts = prepared["Attack_Category"].value_counts()

            for category, count in counts.items():
                category_counts[(split, capture_date, category)] += int(
                    count
                )

            daily_counts[(split, capture_date)] += len(prepared)

            if chunk_number % 5 == 0:
                print(
                    f"  Processed {chunk_number} chunks; "
                    f"{daily_counts[(split, capture_date)]:,} valid rows"
                )

        print(
            f"  Completed: "
            f"{daily_counts[(split, capture_date)]:,} valid records"
        )

    # Save an audit of the newly created experiment.
    audit_rows = []

    for (split, capture_date, category), count in sorted(
        category_counts.items()
    ):
        audit_rows.append({
            "Split": split,
            "Capture_Date": capture_date,
            "Attack_Category": category,
            "Records": count,
        })

    audit_df = pd.DataFrame(audit_rows)

    audit_path = OUTPUT_DIR / "temporal_split_category_counts.csv"
    audit_df.to_csv(audit_path, index=False)

    train_total = sum(
        count for (split, _), count in daily_counts.items()
        if split == "Training"
    )

    validation_total = sum(
        count for (split, _), count in daily_counts.items()
        if split == "Validation"
    )

    print("\nTEMPORAL SPLIT SUMMARY")
    print("=" * 75)
    print(f"Training records:   {train_total:,}")
    print(f"Validation records: {validation_total:,}")
    print(f"Total records:      {train_total + validation_total:,}")

    print("\nDAILY RECORD COUNTS")
    for (split, date), count in sorted(daily_counts.items()):
        print(f"{split:12s} {date}: {count:,}")

    print("\nCATEGORY DISTRIBUTION")
    print(audit_df.to_string(index=False))

    print("\nOUTPUT FILES")
    print(f"Training:   {train_path}")
    print(f"Validation: {validation_path}")
    print(f"Category audit: {audit_path}")

    print("\nTemporal split creation completed.")


if __name__ == "__main__":
    create_temporal_split()
