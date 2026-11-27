
from pathlib import Path
import hashlib

import pandas as pd


def audit_duplicates():
    """Count exact duplicate flow records within and across raw CSV files."""

    data_dir = Path("data/raw")
    chunk_size = 50_000

    # Store hashes already encountered across all files.
    global_hashes = set()

    total_records = 0
    total_within_file_duplicates = 0
    total_cross_file_duplicates = 0

    for file in sorted(data_dir.glob("*.csv")):
        print(f"\n{'=' * 70}")
        print(f"FILE: {file.name}")
        print("=" * 70)

        file_hashes = set()
        within_file_duplicates = 0
        cross_file_duplicates = 0
        valid_records = 0

        for chunk in pd.read_csv(
            file,
            chunksize=chunk_size,
            dtype=str
        ):
            # Remove repeated header rows.
            chunk = chunk[chunk["Label"] != "Label"]

            valid_records += len(chunk)

            # Create a stable hash for each complete record.
            for row in chunk.itertuples(index=False, name=None):
                row_text = "|".join(
                    "" if pd.isna(value) else str(value)
                    for value in row
                )

                row_hash = hashlib.sha256(
                    row_text.encode("utf-8")
                ).hexdigest()

                if row_hash in file_hashes:
                    within_file_duplicates += 1
                else:
                    file_hashes.add(row_hash)

                if row_hash in global_hashes:
                    cross_file_duplicates += 1
                else:
                    global_hashes.add(row_hash)

        print(f"Valid records: {valid_records:,}")
        print(f"Within-file duplicates: {within_file_duplicates:,}")
        print(f"Previously seen records across files: {cross_file_duplicates:,}")

        total_records += valid_records
        total_within_file_duplicates += within_file_duplicates
        total_cross_file_duplicates += cross_file_duplicates

    print("\n" + "=" * 70)
    print("OVERALL DUPLICATE AUDIT")
    print("=" * 70)
    print(f"Total records: {total_records:,}")
    print(f"Within-file duplicates: {total_within_file_duplicates:,}")
    print(f"Cross-file duplicate occurrences: {total_cross_file_duplicates:,}")


if __name__ == "__main__":
    audit_duplicates()
