
from pathlib import Path
import numpy as np
import pandas as pd


def create_training_sample():
    """Create a reproducible class-balanced sample across the full training set."""

    input_file = Path("data/splits/train.csv")
    output_dir = Path("data/samples")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "train_sample.csv"

    sample_per_class = 140_000
    chunk_size = 50_000
    rng = np.random.default_rng(42)

    reservoirs = {
        0: pd.DataFrame(),
        1: pd.DataFrame(),
    }

    for chunk in pd.read_csv(input_file, chunksize=chunk_size):
        for label in (0, 1):
            candidates = chunk[chunk["Label"] == label].copy()

            if candidates.empty:
                continue

            candidates["_random_key"] = rng.random(len(candidates))

            combined = pd.concat(
                [reservoirs[label], candidates],
                ignore_index=True
            )

            reservoirs[label] = (
                combined.nsmallest(sample_per_class, "_random_key")
                .reset_index(drop=True)
            )

        print(
            f"Processed chunk; "
            f"Benign sample: {len(reservoirs[0]):,}; "
            f"Attack sample: {len(reservoirs[1]):,}"
        )

    samples = []

    for label in (0, 1):
        if len(reservoirs[label]) < sample_per_class:
            raise ValueError(f"Insufficient records for class {label}")

        samples.append(reservoirs[label].drop(columns="_random_key"))

    result = pd.concat(samples, ignore_index=True)
    result = result.sample(frac=1, random_state=42).reset_index(drop=True)

    result.to_csv(output_file, index=False)

    print("\nSample saved:", output_file)
    print("Total records:", len(result))
    print("\nClass distribution:")
    print(result["Label"].value_counts())


if __name__ == "__main__":
    create_training_sample()
