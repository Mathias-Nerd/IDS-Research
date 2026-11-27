
"""
Audit feature distribution shift between development training data
and the independent chronological test dataset.

The audit compares benign with benign and attack with attack.
It does not retrain models, change thresholds, or modify test labels.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TEST_FILE = ROOT / "data" / "splits" / "test.csv"
FEATURE_FILE = ROOT / "results" / "development_features.npz"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CHUNK_SIZE = 50_000
SAMPLE_SIZE = 50_000
RANDOM_STATE = 42


# ---------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------

def load_preprocessing_objects():
    """Load the fitted preprocessing objects and selected feature names."""

    imputer = joblib.load(MODEL_DIR / "imputer.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    selected_features = joblib.load(
        MODEL_DIR / "selected_features.pkl"
    )

    return imputer, scaler, selected_features


def prepare_test_features(
    chunk,
    imputer,
    scaler,
    selected_features,
):
    """Apply the existing fitted preprocessing pipeline to a test chunk."""

    labels = pd.to_numeric(
        chunk["Label"],
        errors="coerce",
    )

    if labels.isna().any():
        raise ValueError("Unexpected non-numeric labels in test dataset.")

    if not labels.isin([0, 1]).all():
        raise ValueError("Test dataset contains labels other than 0 and 1.")

    y = labels.to_numpy(dtype=np.int8)

    X = chunk.drop(columns=["Label"], errors="ignore")
    X = X.select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan)

    X = X.reindex(columns=imputer.feature_names_in_)

    X = imputer.transform(X)

    X = pd.DataFrame(
        X,
        columns=imputer.feature_names_in_,
    )

    X = X[selected_features]

    X = scaler.transform(X)

    return X, y


# ---------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------

def update_uniform_sample(
    existing_X,
    existing_keys,
    new_X,
    rng,
    sample_size,
):
    """
    Maintain a uniform random sample using random priorities.

    Keeping the lowest random priorities produces a uniform sample
    without replacement across all processed records.
    """

    if len(new_X) == 0:
        return existing_X, existing_keys

    new_keys = rng.random(len(new_X))

    combined_X = np.concatenate(
        [existing_X, new_X],
        axis=0,
    )

    combined_keys = np.concatenate(
        [existing_keys, new_keys],
    )

    if len(combined_keys) > sample_size:
        indices = np.argpartition(
            combined_keys,
            sample_size - 1,
        )[:sample_size]

        combined_X = combined_X[indices]
        combined_keys = combined_keys[indices]

    return combined_X, combined_keys


def sample_test_data(
    imputer,
    scaler,
    selected_features,
):
    """Obtain a uniform sample of benign and attack test records."""

    rng = np.random.default_rng(RANDOM_STATE)

    samples = {
        0: np.empty((0, len(selected_features))),
        1: np.empty((0, len(selected_features))),
    }

    sample_keys = {
        0: np.empty(0),
        1: np.empty(0),
    }

    total_records = 0
    total_benign = 0
    total_attack = 0

    reader = pd.read_csv(
        TEST_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        X, y = prepare_test_features(
            chunk,
            imputer,
            scaler,
            selected_features,
        )

        total_records += len(y)
        total_benign += int(np.sum(y == 0))
        total_attack += int(np.sum(y == 1))

        for class_value in [0, 1]:

            class_X = X[y == class_value]

            samples[class_value], sample_keys[class_value] = (
                update_uniform_sample(
                    samples[class_value],
                    sample_keys[class_value],
                    class_X,
                    rng,
                    SAMPLE_SIZE,
                )
            )

        print(
            f"Processed chunk {chunk_number} | "
            f"Records: {total_records:,}"
        )

        del X, y, chunk

    print("\nTEST DATA SUMMARY")
    print(f"Total records: {total_records:,}")
    print(f"Benign records: {total_benign:,}")
    print(f"Attack records: {total_attack:,}")

    return samples


# ---------------------------------------------------------------------
# Development training samples
# ---------------------------------------------------------------------

def load_development_samples():
    """Load and uniformly sample each class from development training data."""

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Development feature file not found: {FEATURE_FILE}"
        )

    data = np.load(
        FEATURE_FILE,
        allow_pickle=True,
    )

    X_train = data["X_train"]
    y_train = data["y_train"]

    rng = np.random.default_rng(RANDOM_STATE)

    samples = {}

    for class_value in [0, 1]:

        class_X = X_train[y_train == class_value]

        if len(class_X) == 0:
            raise ValueError(
                f"No development training records for class {class_value}."
            )

        count = min(SAMPLE_SIZE, len(class_X))

        indices = rng.choice(
            len(class_X),
            size=count,
            replace=False,
        )

        samples[class_value] = class_X[indices]

    return samples


# ---------------------------------------------------------------------
# Distribution statistics
# ---------------------------------------------------------------------

def calculate_psi(reference, comparison):
    """Calculate PSI using quantile bins defined by the reference data."""

    quantiles = np.quantile(
        reference,
        np.linspace(0, 1, 11),
    )

    unique_edges = np.unique(quantiles)

    if len(unique_edges) == 1:
        edges = np.array([
            -np.inf,
            unique_edges[0],
            np.inf,
        ])
    else:
        edges = np.concatenate([
            [-np.inf],
            unique_edges[1:-1],
            [np.inf],
        ])

    reference_counts, _ = np.histogram(
        reference,
        bins=edges,
    )

    comparison_counts, _ = np.histogram(
        comparison,
        bins=edges,
    )

    epsilon = 1e-6

    reference_proportions = (
        reference_counts / len(reference)
    )

    comparison_proportions = (
        comparison_counts / len(comparison)
    )

    reference_proportions = np.maximum(
        reference_proportions,
        epsilon,
    )

    comparison_proportions = np.maximum(
        comparison_proportions,
        epsilon,
    )

    psi = np.sum(
        (comparison_proportions - reference_proportions)
        * np.log(
            comparison_proportions / reference_proportions
        )
    )

    return float(psi)


def interpret_psi(value):
    """Return a conventional descriptive PSI category."""

    if value < 0.10:
        return "Low"

    if value < 0.25:
        return "Moderate"

    return "High"


def compare_feature_distributions(
    development_samples,
    test_samples,
    selected_features,
):
    """Compare development and test feature distributions by class."""

    rows = []

    for class_value, class_name in [
        (0, "Benign"),
        (1, "Attack"),
    ]:

        development_X = development_samples[class_value]
        test_X = test_samples[class_value]

        if len(development_X) == 0 or len(test_X) == 0:
            raise ValueError(
                f"Insufficient records for {class_name} comparison."
            )

        print(
            f"\nComparing {class_name}: "
            f"{len(development_X):,} development records, "
            f"{len(test_X):,} test records"
        )

        for feature_index, feature_name in enumerate(
            selected_features
        ):

            reference = development_X[:, feature_index]
            comparison = test_X[:, feature_index]

            ks_result = ks_2samp(
                reference,
                comparison,
            )

            psi = calculate_psi(
                reference,
                comparison,
            )

            rows.append({
                "Traffic_Class": class_name,
                "Feature": feature_name,
                "Development_Mean": float(np.mean(reference)),
                "Test_Mean": float(np.mean(comparison)),
                "Development_Median": float(np.median(reference)),
                "Test_Median": float(np.median(comparison)),
                "KS_Statistic": float(ks_result.statistic),
                "KS_P_Value": float(ks_result.pvalue),
                "PSI": psi,
                "PSI_Interpretation": interpret_psi(psi),
            })

    report = pd.DataFrame(rows)

    report = report.sort_values(
        ["Traffic_Class", "PSI"],
        ascending=[True, False],
    )

    return report


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def audit_feature_drift():
    """Run the feature drift audit and save the results."""

    print("\nFEATURE DISTRIBUTION SHIFT AUDIT")
    print("=" * 70)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_FILE}"
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    imputer, scaler, selected_features = (
        load_preprocessing_objects()
    )

    print("\nLoading development training samples...")

    development_samples = load_development_samples()

    print("\nSampling independent test dataset...")

    test_samples = sample_test_data(
        imputer,
        scaler,
        selected_features,
    )

    print("\nComparing feature distributions...")

    report = compare_feature_distributions(
        development_samples,
        test_samples,
        selected_features,
    )

    output_file = (
        RESULTS_DIR / "feature_drift_audit.csv"
    )

    report.to_csv(
        output_file,
        index=False,
    )

    print("\nFEATURE DRIFT SUMMARY")
    print("=" * 70)

    for class_name in ["Benign", "Attack"]:

        class_report = report[
            report["Traffic_Class"] == class_name
        ]

        print(f"\n{class_name.upper()} — TOP 15 DRIFTED FEATURES")

        print(
            class_report[
                [
                    "Feature",
                    "KS_Statistic",
                    "PSI",
                    "PSI_Interpretation",
                ]
            ]
            .head(15)
            .to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

        print("\nPSI CATEGORY COUNTS")

        print(
            class_report["PSI_Interpretation"]
            .value_counts()
            .reindex(
                ["Low", "Moderate", "High"],
                fill_value=0,
            )
            .to_string()
        )

    print("\nAUDIT COMPLETED")
    print(f"Report saved to: {output_file}")


if __name__ == "__main__":
    audit_feature_drift()
