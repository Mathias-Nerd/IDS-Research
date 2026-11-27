
from pathlib import Path
import pandas as pd


def audit_labels():
    """Count class labels across all cleaned dataset files."""

    data_dir = Path("data/processed")

    for file in sorted(data_dir.glob("*.csv")):
        print(f"\n{'=' * 60}")
        print(file.name)
        print("=" * 60)

        counts = {}

        for chunk in pd.read_csv(
            file,
            usecols=["Label"],
            chunksize=100_000,
            dtype=str
        ):
            chunk_counts = chunk["Label"].value_counts()

            for label, count in chunk_counts.items():
                counts[label] = counts.get(label, 0) + int(count)

        for label, count in sorted(counts.items()):
            print(f"{label}: {count:,}")

        print(f"Total: {sum(counts.values()):,}")


if __name__ == "__main__":
    audit_labels()
