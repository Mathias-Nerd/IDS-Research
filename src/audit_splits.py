
from pathlib import Path
import pandas as pd


def audit_splits():
    """Verify row counts and binary class distributions in each split."""

    split_dir = Path("data/splits")

    for file in sorted(split_dir.glob("*.csv")):
        counts = {}
        total = 0

        for chunk in pd.read_csv(
            file,
            usecols=["Label"],
            chunksize=100_000,
            dtype=str
        ):
            values = chunk["Label"].value_counts(dropna=False)

            for label, count in values.items():
                counts[str(label)] = counts.get(str(label), 0) + int(count)

            total += len(chunk)

        print(f"\n{file.name}")
        print("-" * 40)
        print(f"Total records: {total:,}")

        for label, count in sorted(counts.items()):
            print(f"Class {label}: {count:,}")

        if set(counts).issubset({"0", "1"}) and {"0", "1"}.issubset(counts):
            print("Status: Both binary classes present")
        else:
            print("WARNING: Unexpected or missing class labels")


if __name__ == "__main__":
    audit_splits()
