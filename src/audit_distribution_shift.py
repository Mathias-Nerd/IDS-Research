
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def audit_distribution_shift():
    """Compare training and validation feature distributions separately by class."""

    train_file = Path("data/samples/train_sample.csv")
    validation_file = Path("data/splits/validation.csv")
    output_file = Path("results/distribution_shift_by_class.csv")

    # Load selected features
    selected_features = joblib.load("models/selected_features.pkl")

    print("Loading training dataset...")
    train = pd.read_csv(train_file)

    print("Loading validation dataset...")
    validation = pd.read_csv(validation_file)

    # Replace infinite values with missing values
    train = train.replace([np.inf, -np.inf], np.nan)
    validation = validation.replace([np.inf, -np.inf], np.nan)

    results = []

    # Compare each class independently
    for label in [0, 1]:

        class_name = "Benign" if label == 0 else "Attack"

        print(f"\nAuditing {class_name} traffic...")

        train_class = train[train["Label"] == label]
        validation_class = validation[validation["Label"] == label]

        print(f"Training records: {len(train_class):,}")
        print(f"Validation records: {len(validation_class):,}")

        for feature in selected_features:

            train_values = train_class[feature].dropna()
            validation_values = validation_class[feature].dropna()

            if len(train_values) == 0 or len(validation_values) == 0:
                continue

            # Use reproducible samples for the KS test
            train_sample = train_values.sample(
                n=min(20000, len(train_values)),
                random_state=42
            )

            validation_sample = validation_values.sample(
                n=min(20000, len(validation_values)),
                random_state=42
            )

            # Kolmogorov-Smirnov two-sample test
            statistic, p_value = ks_2samp(
                train_sample,
                validation_sample
            )

            results.append({
                "Class": class_name,
                "Feature": feature,
                "Training_Median": train_values.median(),
                "Validation_Median": validation_values.median(),
                "KS_Statistic": statistic,
                "P_Value": p_value
            })

    # Create report
    report = pd.DataFrame(results)

    report = report.sort_values(
        ["Class", "KS_Statistic"],
        ascending=[True, False]
    )

    # Save results
    output_file.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_file, index=False)

    # Display results
    for class_name in ["Benign", "Attack"]:

        class_report = report[report["Class"] == class_name]

        print(f"\n{'=' * 65}")
        print(f"{class_name.upper()} DISTRIBUTION SHIFT RESULTS")
        print(f"{'=' * 65}")

        print(
            class_report.head(15).to_string(index=False)
        )

        severe_shift = (
            class_report["KS_Statistic"] > 0.5
        ).sum()

        print(
            f"\nFeatures with KS statistic above 0.5: "
            f"{severe_shift}/{len(class_report)}"
        )

    print("\nAUDIT COMPLETED")
    print(f"Total feature comparisons: {len(report)}")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    audit_distribution_shift()
