
from pathlib import Path
import pandas as pd


def prepare_splits():
    """Create binary chronological splits with consistently aligned columns."""

    data_dir = Path("data/processed")
    output_dir = Path("data/splits")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(data_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError("No cleaned CSV files found.")

    # Use the first file to establish the reference column order.
    common_columns = list(pd.read_csv(files[0], nrows=0).columns)

    required_columns = {"Timestamp", "Label"}
    if not required_columns.issubset(common_columns):
        raise ValueError("Required Timestamp or Label column is missing.")

    # Exclude timestamps from model predictors.
    model_columns = [
        column for column in common_columns
        if column != "Timestamp"
    ]

    train_days = {
        "Wednesday-14-02-2018",
        "Thursday-15-02-2018",
        "Friday-16-02-2018",
        "Thuesday-20-02-2018",
        "Wednesday-21-02-2018",
        "Thursday-22-02-2018",
        "Friday-23-02-2018",
    }

    validation_days = {"Wednesday-28-02-2018"}

    test_days = {
        "Thursday-01-03-2018",
        "Friday-02-03-2018",
    }

    output_files = {
        "train": output_dir / "train.csv",
        "validation": output_dir / "validation.csv",
        "test": output_dir / "test.csv",
    }

    # Prevent accidental appending to old split files.
    for output_file in output_files.values():
        if output_file.exists():
            output_file.unlink()

    totals = {"train": 0, "validation": 0, "test": 0}
    chunk_size = 50_000

    for file in files:
        day = file.name.split("_TrafficForML")[0]

        if day in train_days:
            partition = "train"
        elif day in validation_days:
            partition = "validation"
        elif day in test_days:
            partition = "test"
        else:
            raise ValueError(f"Unassigned capture day: {day}")

        output_file = output_files[partition]

        print(f"\nProcessing {file.name} -> {partition}")

        for chunk in pd.read_csv(
            file,
            chunksize=chunk_size,
            dtype=str,
        ):
            # Remove repeated headers.
            chunk.columns = chunk.columns.str.strip()
            chunk = chunk[chunk["Label"].str.strip() != "Label"].copy()

            # Confirm all reference columns exist.
            missing = set(common_columns) - set(chunk.columns)
            if missing:
                raise ValueError(
                    f"Missing columns in {file.name}: {sorted(missing)}"
                )

            # Align columns by name and use consistent ordering.
            chunk = chunk[common_columns].copy()

            # Remove rows without valid labels.
            chunk = chunk[chunk["Label"].notna()].copy()
            chunk["Label"] = chunk["Label"].str.strip()

            # Convert Benign to 0 and all attack classes to 1.
            chunk["Label"] = (
                chunk["Label"] != "Benign"
            ).astype("int8")

            # Remove timestamp from model input.
            chunk = chunk[model_columns]

            chunk.to_csv(
                output_file,
                mode="a",
                header=not output_file.exists(),
                index=False,
            )

            totals[partition] += len(chunk)

        print(f"Completed {partition}")

    print("\nFINAL PARTITION COUNTS")
    for partition, count in totals.items():
        print(f"{partition}: {count:,}")

    print("\nSplit preparation completed.")


if __name__ == "__main__":
    prepare_splits()
