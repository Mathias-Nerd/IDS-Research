"""
Audit model score distributions on the independent chronological test set.

This script compares benign and attack score distributions for each trained
model. It does not retrain models or tune decision thresholds.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TEST_FILE = ROOT / "data" / "splits" / "test.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CHUNK_SIZE = 50_000

MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "Linear SVM": "linear_svm.pkl",
    "Neural Network": "neural_network.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
}


# ---------------------------------------------------------------------
# Data preparation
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
    """Apply the previously fitted preprocessing pipeline to a test chunk."""

    labels = chunk["Label"].astype(str).str.strip().str.lower()

    y = (
        labels.isin(["attack", "1", "true", "malicious"])
        .astype(np.int8)
        .to_numpy()
    )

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
# Model score extraction
# ---------------------------------------------------------------------

def get_model_scores(model, X):
    """Return continuous model scores using a consistent positive-class direction."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)

        classes = list(model.classes_)

        positive_index = classes.index(1)

        return probabilities[:, positive_index]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)

        if scores.ndim == 1:
            return scores

        classes = list(model.classes_)

        positive_index = classes.index(1)

        return scores[:, positive_index]

    raise ValueError(
        f"Model {type(model).__name__} has no supported score method."
    )


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def calculate_distribution(scores):
    """Calculate descriptive statistics for one score distribution."""

    scores = np.asarray(scores, dtype=np.float64)

    if scores.size == 0:
        raise ValueError("Cannot calculate statistics for an empty distribution.")

    percentiles = np.percentile(
        scores,
        [1, 5, 25, 50, 75, 95, 99],
    )

    return {
        "Count": int(scores.size),
        "Mean": float(np.mean(scores)),
        "Standard_Deviation": float(np.std(scores)),
        "Minimum": float(np.min(scores)),
        "P01": float(percentiles[0]),
        "P05": float(percentiles[1]),
        "P25": float(percentiles[2]),
        "Median": float(percentiles[3]),
        "P75": float(percentiles[4]),
        "P95": float(percentiles[5]),
        "P99": float(percentiles[6]),
        "Maximum": float(np.max(scores)),
    }


# ---------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------

def audit_test_score_distributions():
    """Audit benign and attack scores for all models on the final test set."""

    print("\nFINAL TEST SCORE DISTRIBUTION AUDIT")
    print("=" * 70)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_FILE}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    imputer, scaler, selected_features = (
        load_preprocessing_objects()
    )

    models = {}

    for model_name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing model: {model_path}"
            )

        models[model_name] = joblib.load(model_path)

    score_storage = {
        model_name: {
            0: [],
            1: [],
        }
        for model_name in models
    }

    total_records = 0
    total_benign = 0
    total_attack = 0

    chunk_number = 0

    reader = pd.read_csv(
        TEST_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk in reader:

        chunk_number += 1

        X, y = prepare_test_features(
            chunk,
            imputer,
            scaler,
            selected_features,
        )

        total_records += len(y)

        total_benign += int(np.sum(y == 0))
        total_attack += int(np.sum(y == 1))

        for model_name, model in models.items():

            scores = get_model_scores(model, X)

            score_storage[model_name][0].append(
                scores[y == 0]
            )

            score_storage[model_name][1].append(
                scores[y == 1]
            )

        print(
            f"Processed chunk {chunk_number} | "
            f"Records: {total_records:,}"
        )

        del X, y, chunk

    # -------------------------------------------------------------
    # Calculate and save distributions
    # -------------------------------------------------------------

    report_rows = []

    for model_name in models:

        for class_value, class_name in [
            (0, "Benign"),
            (1, "Attack"),
        ]:

            scores = np.concatenate(
                score_storage[model_name][class_value]
            )

            statistics = calculate_distribution(scores)

            report_rows.append({
                "Model": model_name,
                "Traffic_Class": class_name,
                **statistics,
            })

    report = pd.DataFrame(report_rows)

    output_file = (
        RESULTS_DIR / "test_score_distributions.csv"
    )

    report.to_csv(
        output_file,
        index=False,
    )

    # -------------------------------------------------------------
    # Display summary
    # -------------------------------------------------------------

    print("\nTEST DATASET SUMMARY")
    print("-" * 70)

    print(f"Total records: {total_records:,}")
    print(f"Benign records: {total_benign:,}")
    print(f"Attack records: {total_attack:,}")

    print("\nTEST SCORE DISTRIBUTIONS")
    print("-" * 70)

    display_columns = [
        "Model",
        "Traffic_Class",
        "Count",
        "Mean",
        "Median",
        "P05",
        "P95",
        "P99",
    ]

    print(
        report[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nAUDIT COMPLETED")
    print(f"Report saved to: {output_file}")


if __name__ == "__main__":
    audit_test_score_distributions()
