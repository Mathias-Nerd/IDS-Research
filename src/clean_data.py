
from pathlib import Path
import pandas as pd
import numpy as np


def clean_dataset():
    """Clean the CIC-IDS2018 CSV files using memory-efficient chunk processing."""

    raw_dir = Path("data/raw")
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = 50_000
    total_rows = 0

    for file in sorted(raw_dir.glob("*.csv")):
        output_file = output_dir / file.name
        first_chunk = True
        file_rows = 0

        print(f"\nProcessing: {file.name}")

        for chunk in pd.read_csv(
            file,
            chunksize=chunk_size,
            dtype=str,
            low_memory=False
        ):
            # Remove repeated CSV header rows.
            chunk = chunk[chunk["Label"] != "Label"].copy()

            # Remove leading/trailing spaces from column names and labels.
            chunk.columns = chunk.columns.str.strip()
            chunk["Label"] = chunk["Label"].str.strip()

            # Convert numeric feature columns.
            excluded = {
                "Flow ID", "Src IP", "Dst IP", "Timestamp", "Label"
            }

            for column in chunk.columns:
                if column not in excluded:
                    chunk[column] = pd.to_numeric(
                        chunk[column], errors="coerce"
                    )

            # Replace positive and negative infinity with missing values.
            numeric_columns = chunk.select_dtypes(
                include=["number"]
            ).columns

            chunk[numeric_columns] = chunk[numeric_columns].replace(
                [np.inf, -np.inf], np.nan
            )

            # Save cleaned chunk.
            chunk.to_csv(
                output_file,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False
            )

            first_chunk = False
            file_rows += len(chunk)
            total_rows += len(chunk)

        print(f"Clean records: {file_rows:,}")

    print(f"\nTotal cleaned records: {total_rows:,}")
    print("Cleaning completed.")


if __name__ == "__main__":
    clean_dataset()
