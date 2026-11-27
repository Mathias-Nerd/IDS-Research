
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def create_development_split():
    """Create reproducible category-stratified development training and validation datasets."""

    raw_dir = Path("data/raw")
    split_dir = Path("data/splits")
    sample_dir = Path("data/samples")

    sample_dir.mkdir(parents=True, exist_ok=True)

    train_reference = split_dir / "train.csv"

    # Sampling configuration
    benign_sample_limit = 120_000
    attack_sample_limit = 10_000
    chunk_size = 100_000
    random_seed = 42

    training_dates = {
        "14-02-2018",
        "15-02-2018",
        "16-02-2018",
        "20-02-2018",
        "21-02-2018",
        "22-02-2018",
        "23-02-2018",
    }

    rng = np.random.default_rng(random_seed)

    # Obtain the exact predictor columns from the corrected training split.
    if not train_reference.exists():
        raise FileNotFoundError(train_reference)

    reference_columns = pd.read_csv(
        train_reference,
        nrows=0
    ).columns.tolist()

    if "Label" not in reference_columns:
        raise ValueError("Label column missing from train.csv")

    feature_columns = [
        column for column in reference_columns
        if column != "Label"
    ]

    # One reservoir for benign traffic and one for each attack category.
    reservoirs = {}
    reservoir_limits = {"benign": benign_sample_limit}

    files = sorted(raw_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError("No raw CSV files found.")

    for file in files:

        match = re.search(r"(\d{2}-\d{2}-\d{4})", file.name)

        if not match:
            print(f"Skipping unrecognised file: {file.name}")
            continue

        capture_date = match.group(1)

        if capture_date not in training_dates:
            continue

        print(f"\nProcessing {file.name}")

        # Read header and match columns after trimming whitespace.
        raw_header = pd.read_csv(file, nrows=0).columns.tolist()

        header_lookup = {
            str(column).strip(): column
            for column in raw_header
        }

        required_columns = feature_columns + ["Label"]

        missing_columns = [
            column for column in required_columns
            if column not in header_lookup
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {file.name}: {missing_columns}"
            )

        raw_usecols = [
            header_lookup[column]
            for column in required_columns
        ]

        for chunk in pd.read_csv(
            file,
            usecols=raw_usecols,
            chunksize=chunk_size
        ):

            # Standardise column names.
            chunk.columns = [
                str(column).strip()
                for column in chunk.columns
            ]

            labels = chunk["Label"].astype("string").str.strip()

            # Remove repeated header rows.
            valid_rows = labels.notna() & (
                labels.str.lower() != "label"
            )

            chunk = chunk.loc[valid_rows].copy()
            labels = labels.loc[valid_rows].str.lower()

            if chunk.empty:
                continue

            chunk["Attack_Category"] = labels.to_numpy()

            # Convert original categories to binary classification labels.
            chunk["Label"] = (
                chunk["Attack_Category"] != "benign"
            ).astype("int8")

            chunk["Capture_Date"] = capture_date

            # Convert predictors to numeric values.
            for feature in feature_columns:
                chunk[feature] = pd.to_numeric(
                    chunk[feature],
                    errors="coerce"
                )

            # Replace infinite values with missing values.
            chunk[feature_columns] = chunk[
                feature_columns
            ].replace([np.inf, -np.inf], np.nan)

            # Reservoir sampling by original category.
            for category, category_rows in chunk.groupby(
                "Attack_Category",
                sort=False
            ):

                if category not in reservoir_limits:
                    if category == "benign":
                        reservoir_limits[category] = benign_sample_limit
                    else:
                        reservoir_limits[category] = attack_sample_limit

                limit = reservoir_limits[category]

                category_rows = category_rows.copy()

                category_rows["_random_key"] = rng.random(
                    len(category_rows)
                )

                if category not in reservoirs:
                    reservoirs[category] = category_rows

                else:
                    reservoirs[category] = pd.concat(
                        [reservoirs[category], category_rows],
                        ignore_index=True
                    )

                # Retain only the smallest random keys.
                reservoirs[category] = (
                    reservoirs[category]
                    .nsmallest(limit, "_random_key")
                    .reset_index(drop=True)
                )

            print(
                f"Processed chunk. "
                f"Categories collected: {len(reservoirs)}"
            )

    if not reservoirs:
        raise RuntimeError("No records were collected.")

    # Combine all category reservoirs.
    sampled_data = pd.concat(
        reservoirs.values(),
        ignore_index=True
    )

    sampled_data = sampled_data.drop(
        columns=["_random_key"]
    )

    # Check that every category has enough records for stratification.
    category_counts = sampled_data["Attack_Category"].value_counts()

    insufficient = category_counts[category_counts < 2]

    if not insufficient.empty:
        raise ValueError(
            "Some categories have fewer than two records:\n"
            f"{insufficient}"
        )

    print("\nSAMPLED CATEGORY DISTRIBUTION")
    print(category_counts.to_string())

    # Split while preserving original attack-category representation.
    development_train, development_validation = train_test_split(
        sampled_data,
        test_size=0.20,
        random_state=random_seed,
        stratify=sampled_data["Attack_Category"]
    )

    # Shuffle each partition reproducibly.
    development_train = development_train.sample(
        frac=1,
        random_state=random_seed
    ).reset_index(drop=True)

    development_validation = development_validation.sample(
        frac=1,
        random_state=random_seed
    ).reset_index(drop=True)

    train_output = sample_dir / "development_train.csv"
    validation_output = sample_dir / "development_validation.csv"

    development_train.to_csv(
        train_output,
        index=False
    )

    development_validation.to_csv(
        validation_output,
        index=False
    )

    # Report category distribution in both partitions.
    distribution = pd.crosstab(
        sampled_data["Attack_Category"],
        sampled_data.index.map(
            lambda index: "Sampled"
        )
    )

    train_counts = development_train[
        "Attack_Category"
    ].value_counts()

    validation_counts = development_validation[
        "Attack_Category"
    ].value_counts()

    report = pd.DataFrame({
        "Total_Sampled": category_counts,
        "Training": train_counts,
        "Development_Validation": validation_counts
    }).fillna(0).astype("int64")

    report = report.sort_values("Total_Sampled", ascending=False)

    report.to_csv(
        Path("results/development_category_distribution.csv")
        if Path("results").exists()
        else sample_dir / "development_category_distribution.csv"
    )

    print("\n" + "=" * 70)
    print("DEVELOPMENT DATASET SUMMARY")
    print("=" * 70)

    print(report.to_string())

    print("\nBinary label distribution:")

    print("\nTraining:")
    print(development_train["Label"].value_counts().sort_index())

    print("\nDevelopment validation:")
    print(
        development_validation["Label"]
        .value_counts()
        .sort_index()
    )

    print("\nTotal training records:", len(development_train))
    print("Total validation records:", len(development_validation))

    print(f"\nSaved: {train_output}")
    print(f"Saved: {validation_output}")


if __name__ == "__main__":
    create_development_split()
