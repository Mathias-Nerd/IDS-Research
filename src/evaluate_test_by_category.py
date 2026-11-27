
"""
Evaluate IDS models separately on the unseen Bot and Infiltration
attack categories in the original March 2018 CIC-IDS2018 captures.

Benign traffic is compared with attacks from the same capture date.
The existing models and fitted preprocessing objects are not modified.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


RAW_DIR = Path("data/raw")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

CHUNK_SIZE = 50_000

CAPTURE_FILES = {
    "2018-03-01": (
        RAW_DIR / "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
    ),
    "2018-03-02": (
        RAW_DIR / "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv"
    ),
}

MODEL_FILES = {
    "Random Forest": MODEL_DIR / "random_forest.pkl",
    "Linear SVM": MODEL_DIR / "linear_svm.pkl",
    "Neural Network": MODEL_DIR / "neural_network.pkl",
    "Gradient Boosting": MODEL_DIR / "gradient_boosting.pkl",
}


def normalise_label(value):
    """Standardise raw CIC-IDS2018 labels and discard invalid headers."""
    label = str(value).strip().lower()

    if label in {"label", "nan", ""}:
        return None

    if label in {"benign", "normal"}:
        return "Benign"

    if label == "bot":
        return "Bot"

    if label in {"infilteration", "infiltration"}:
        return "Infiltration"

    return label


def get_attack_scores(model, X):
    """Return continuous scores representing the attack class."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        classes = list(model.classes_)
        positive_index = classes.index(1)
        return probabilities[:, positive_index]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)

        classes = list(model.classes_)
        if len(classes) == 2 and classes[1] != 1:
            scores = -scores

        return scores

    raise ValueError(
        f"{type(model).__name__} has no supported scoring method."
    )


def calculate_metrics(y_true, y_pred, scores):
    """Calculate binary classification metrics and confusion matrix values."""
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    try:
        roc_auc = roc_auc_score(y_true, scores)
    except ValueError:
        roc_auc = np.nan

    try:
        pr_auc = average_precision_score(y_true, scores)
    except ValueError:
        pr_auc = np.nan

    return {
        "Records": len(y_true),
        "Benign": int(np.sum(y_true == 0)),
        "Attacks": int(np.sum(y_true == 1)),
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
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
    }


def load_models():
    """Load the four previously trained models."""
    models = {}

    for name, path in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

        models[name] = joblib.load(path)

    return models


def load_preprocessing():
    """Load the fitted preprocessing objects and feature definitions."""
    required_files = [
        MODEL_DIR / "imputer.pkl",
        MODEL_DIR / "scaler.pkl",
        MODEL_DIR / "selected_features.pkl",
        MODEL_DIR / "original_features.pkl",
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Preprocessing file not found: {path}")

    imputer = joblib.load(required_files[0])
    scaler = joblib.load(required_files[1])
    selected_features = joblib.load(required_files[2])
    original_features = joblib.load(required_files[3])

    return imputer, scaler, selected_features, original_features


def prepare_features(
    chunk,
    imputer,
    scaler,
    selected_features,
    original_features,
):
    """Apply the existing fitted imputer, feature selection and scaler."""
    numeric_data = chunk.reindex(columns=original_features)

    for column in original_features:
        numeric_data[column] = pd.to_numeric(
            numeric_data[column],
            errors="coerce",
        )

    numeric_data = numeric_data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    imputed = imputer.transform(numeric_data)

    feature_indices = [
        original_features.index(feature)
        for feature in selected_features
    ]

    selected_data = imputed[:, feature_indices]

    return scaler.transform(selected_data)


def create_storage(models):
    """Create containers for predictions and scores for every evaluation."""
    groups = [
        "Infiltration - 1 March",
        "Bot - 2 March",
        "Combined March test",
    ]

    storage = {}

    for group in groups:
        storage[group] = {}

        for model_name in models:
            storage[group][model_name] = {
                "y_true": [],
                "y_pred": [],
                "scores": [],
            }

    return storage


def append_results(storage, group, model_name, y, predictions, scores):
    """Append a chunk of evaluation results to the selected group."""
    storage[group][model_name]["y_true"].append(y.astype(np.int8))
    storage[group][model_name]["y_pred"].append(
        predictions.astype(np.int8)
    )
    storage[group][model_name]["scores"].append(
        np.asarray(scores, dtype=np.float32)
    )


def evaluate_test_by_category():
    """Evaluate all existing models on each unseen test attack category."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    models = load_models()

    imputer, scaler, selected_features, original_features = (
        load_preprocessing()
    )

    storage = create_storage(models)

    print("\nCATEGORY-SPECIFIC TEST EVALUATION")
    print("=" * 75)

    for capture_date, file_path in CAPTURE_FILES.items():
        if not file_path.exists():
            raise FileNotFoundError(
                f"Raw capture file not found: {file_path}"
            )

        print(f"\nProcessing: {file_path.name}")

        chunk_number = 0

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            chunk_number += 1

            if "Label" not in chunk.columns:
                raise ValueError(
                    f"Label column missing from {file_path.name}"
                )

            labels = chunk["Label"].map(normalise_label)

            valid_mask = labels.isin(
                ["Benign", "Bot", "Infiltration"]
            )

            if not valid_mask.any():
                continue

            valid_chunk = chunk.loc[valid_mask]
            valid_labels = labels.loc[valid_mask].to_numpy()

            y_all = (valid_labels != "Benign").astype(np.int8)

            X = prepare_features(
                valid_chunk,
                imputer,
                scaler,
                selected_features,
                original_features,
            )

            # Identify the same-date category comparison.
            if capture_date == "2018-03-01":
                category = "Infiltration"
                group_name = "Infiltration - 1 March"

            elif capture_date == "2018-03-02":
                category = "Bot"
                group_name = "Bot - 2 March"

            else:
                raise ValueError(
                    f"Unexpected capture date: {capture_date}"
                )

            category_mask = np.isin(
                valid_labels,
                ["Benign", category],
            )

            for model_name, model in models.items():
                predictions_all = model.predict(X).astype(np.int8)
                scores_all = get_attack_scores(model, X)

                # Combined evaluation for all March test records.
                append_results(
                    storage,
                    "Combined March test",
                    model_name,
                    y_all,
                    predictions_all,
                    scores_all,
                )

                # Same-date benign traffic versus one attack category.
                append_results(
                    storage,
                    group_name,
                    model_name,
                    y_all[category_mask],
                    predictions_all[category_mask],
                    scores_all[category_mask],
                )

            if chunk_number % 5 == 0:
                print(
                    f"  Processed {chunk_number} chunks "
                    f"({chunk_number * CHUNK_SIZE:,} approximate rows)"
                )

        print(f"  Completed capture date: {capture_date}")

    # Calculate and save final metrics.
    results = []

    for group_name, model_results in storage.items():
        for model_name, values in model_results.items():

            if not values["y_true"]:
                continue

            y_true = np.concatenate(values["y_true"])
            y_pred = np.concatenate(values["y_pred"])
            scores = np.concatenate(values["scores"])

            metrics = calculate_metrics(
                y_true,
                y_pred,
                scores,
            )

            results.append({
                "Evaluation": group_name,
                "Model": model_name,
                **metrics,
            })

    results_df = pd.DataFrame(results)

    output_path = RESULTS_DIR / "test_category_evaluation.csv"
    results_df.to_csv(output_path, index=False)

    print("\nCATEGORY-SPECIFIC EVALUATION RESULTS")
    print("=" * 110)

    display_columns = [
        "Evaluation",
        "Model",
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
        "TP",
        "FN",
        "FP",
        "TN",
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    evaluate_test_by_category()
