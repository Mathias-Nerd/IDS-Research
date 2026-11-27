"""
Evaluate trained models on the untouched known-category temporal validation day.

Validation data is processed in chunks to reduce memory usage.
Evaluation includes overall metrics and per-attack-category comparisons
against benign traffic from the same capture day.
"""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)


VALIDATION_FILE = Path(
    "data/temporal_experiment/temporal_validation.csv.gz"
)

MODEL_DIR = Path("models/temporal_experiment")
RESULTS_DIR = Path("results/temporal_experiment")

CHUNK_SIZE = 50_000


def load_artifacts():
    """Load the temporal preprocessing artifacts and trained classifiers."""
    imputer = joblib.load(MODEL_DIR / "temporal_imputer.pkl")
    scaler = joblib.load(MODEL_DIR / "temporal_scaler.pkl")
    original_features = joblib.load(
        MODEL_DIR / "temporal_original_features.pkl"
    )
    selected_features = joblib.load(
        MODEL_DIR / "temporal_selected_features.pkl"
    )

    models = {
        "Random Forest": joblib.load(
            MODEL_DIR / "random_forest.pkl"
        ),
        "Linear SVM": joblib.load(
            MODEL_DIR / "linear_svm.pkl"
        ),
        "Neural Network": joblib.load(
            MODEL_DIR / "neural_network.pkl"
        ),
        "Gradient Boosting": joblib.load(
            MODEL_DIR / "gradient_boosting.pkl"
        ),
    }

    return imputer, scaler, original_features, selected_features, models


def get_scores(model, X):
    """Return continuous attack scores for ROC-AUC and PR-AUC."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    if hasattr(model, "decision_function"):
        return model.decision_function(X)

    raise AttributeError(
        "Model has neither predict_proba nor decision_function."
    )


def calculate_metrics(y_true, y_pred, scores):
    """Calculate comprehensive binary classification metrics."""
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    metrics = {
        "Records": len(y_true),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "Specificity": specificity,
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, scores),
        "PR_AUC": average_precision_score(y_true, scores),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }

    return metrics


def prepare_validation_chunk(
    chunk,
    original_features,
    selected_features,
    imputer,
    scaler,
):
    """Transform validation features using training-fitted artifacts."""
    feature_data = chunk.reindex(columns=original_features).copy()

    for column in original_features:
        feature_data[column] = pd.to_numeric(
            feature_data[column], errors="coerce"
        )

    feature_data = feature_data.replace(
        [np.inf, -np.inf], np.nan
    )

    X_imputed = imputer.transform(feature_data)

    selected_indices = [
        original_features.index(feature)
        for feature in selected_features
    ]

    X_selected = X_imputed[:, selected_indices]

    X_scaled = scaler.transform(X_selected)

    return X_scaled


def collect_validation_predictions(
    imputer,
    scaler,
    original_features,
    selected_features,
    models,
):
    """Process validation data in chunks and collect model predictions."""
    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation file not found: {VALIDATION_FILE}"
        )

    collected = {
        name: {
            "y_true": [],
            "y_pred": [],
            "scores": [],
            "categories": [],
        }
        for name in models
    }

    total_records = 0

    print("\nTEMPORAL VALIDATION EVALUATION")
    print("=" * 75)
    print(f"Validation file: {VALIDATION_FILE}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    start_time = time.time()

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            VALIDATION_FILE,
            compression="gzip",
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        X = prepare_validation_chunk(
            chunk,
            original_features,
            selected_features,
            imputer,
            scaler,
        )

        y_true = pd.to_numeric(
            chunk["Label"], errors="coerce"
        ).to_numpy(dtype=np.int8)

        categories = chunk["Attack_Category"].astype(str).to_numpy()

        total_records += len(chunk)

        for name, model in models.items():
            predictions = model.predict(X)
            scores = get_scores(model, X)

            collected[name]["y_true"].append(y_true)
            collected[name]["y_pred"].append(predictions)
            collected[name]["scores"].append(scores)
            collected[name]["categories"].append(categories)

        print(
            f"Chunk {chunk_number}: "
            f"{total_records:,} records processed"
        )

    elapsed = time.time() - start_time

    print(f"\nTotal validation records: {total_records:,}")
    print(f"Evaluation processing time: {elapsed:.2f} seconds")

    for name in models:
        for key in collected[name]:
            collected[name][key] = np.concatenate(
                collected[name][key]
            )

    return collected


def evaluate_overall(collected):
    """Evaluate all models on the complete temporal validation set."""
    results = []

    for name, data in collected.items():
        metrics = calculate_metrics(
            data["y_true"],
            data["y_pred"],
            data["scores"],
        )

        metrics["Model"] = name
        metrics["Evaluation"] = "Overall Temporal Validation"

        results.append(metrics)

    return pd.DataFrame(results)


def evaluate_by_category(collected):
    """Evaluate each attack category against same-day benign traffic."""
    results = []

    for name, data in collected.items():
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        scores = data["scores"]
        categories = data["categories"]

        benign_mask = categories == "Benign"

        attack_categories = sorted(
            category
            for category in np.unique(categories)
            if category != "Benign"
        )

        for attack_category in attack_categories:
            category_mask = (
                benign_mask | (categories == attack_category)
            )

            y_category = y_true[category_mask]
            pred_category = y_pred[category_mask]
            score_category = scores[category_mask]

            metrics = calculate_metrics(
                y_category,
                pred_category,
                score_category,
            )

            metrics["Model"] = name
            metrics["Evaluation"] = attack_category

            results.append(metrics)

    return pd.DataFrame(results)


def save_results(overall, per_category):
    """Save evaluation reports and print their summaries."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    overall_file = (
        RESULTS_DIR / "temporal_validation_overall_metrics.csv"
    )

    category_file = (
        RESULTS_DIR / "temporal_validation_category_metrics.csv"
    )

    overall.to_csv(overall_file, index=False)
    per_category.to_csv(category_file, index=False)

    display_columns = [
        "Model",
        "Evaluation",
        "Records",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Specificity",
        "Balanced_Accuracy",
        "MCC",
        "ROC_AUC",
        "PR_AUC",
        "TN",
        "FP",
        "FN",
        "TP",
    ]

    print("\nOVERALL TEMPORAL VALIDATION RESULTS")
    print("=" * 110)
    print(
        overall[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nPER-CATEGORY TEMPORAL VALIDATION RESULTS")
    print("=" * 110)
    print(
        per_category[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nSAVED REPORTS")
    print("=" * 75)
    print(overall_file)
    print(category_file)


def main():
    """Execute the temporal validation evaluation pipeline."""
    (
        imputer,
        scaler,
        original_features,
        selected_features,
        models,
    ) = load_artifacts()

    print("\nLOADED TEMPORAL MODELS")
    print("=" * 75)
    for name in models:
        print(name)

    collected = collect_validation_predictions(
        imputer,
        scaler,
        original_features,
        selected_features,
        models,
    )

    overall = evaluate_overall(collected)
    per_category = evaluate_by_category(collected)

    save_results(overall, per_category)


if __name__ == "__main__":
    main()