import pandas as pd
from pathlib import Path

def inspect_labels():
    """Count the occurrences of each label in every raw dataset file."""

    data_dir = Path("data/raw")

    for file in sorted(data_dir.glob("*.csv")):
        print(f"\n{'=' * 70}")
        print(f"File: {file.name}")
        print("=" * 70)

        labels = pd.read_csv(file, usecols=["Label"])

        print(labels["Label"].value_counts(dropna=False))
        print(f"\nTotal records: {len(labels):,}")


inspect_labels()