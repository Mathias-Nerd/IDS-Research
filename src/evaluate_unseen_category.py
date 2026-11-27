
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef
)


def load_preprocessing_objects(model_dir):
    """Load the fitted preprocessing objects and feature definitions."""
    imputer = joblib.load(model_dir / "imputer.pkl")
    scaler = joblib.load(model_dir / "scaler.pkl")

    selected_features = joblib.load(
        model_dir / "selected_features.pkl"
    )

    original_features = joblib.load(
        model_dir / "original_features.pkl"
    )

    return imputer, scaler, selected_features, original_features


def prepare_features(chunk, imputer, scaler,
                     selected_features, original_features):
    """Apply the existing training preprocessing to a data chunk."""
    X = chunk.reindex(columns=original_features)

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    X_imputed = imputer.transform(X)

    feature_indices = [
        original_features.index(feature)
        for feature in selected_features
    ]

    X_selected = X_imputed[:, feature_indices]

    return scaler.transform(X_selected)


def get_prediction_scores(model, X):
    """Return continuous scores for the positive attack class."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        positive_index = list(model.classes_).index(1)
        return probabilities[:, positive_index]

    if hasattr(model, "decision_function"):
        return model.decision_function(X)

    raise ValueError(
        "Model does not support continuous prediction scores."
    )


def calculate_metrics(y_true, predictions, scores):
    """Calculate comprehensive binary classification metrics."""
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp) if (tn + fp) > 0 else 0
    )

    fpr = (
        fp / (fp + tn) if (fp + tn) > 0 else 0
    )

    return {
        "Records": len(y_true),
        "Benign_Records": int(np.sum(y_true == 0)),
        "Infilteration_Records": int(np.sum(y_true == 1)),
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Specificity": specificity,
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "MCC": matthews_corrcoef(y_true, predictions),
        "ROC_AUC": roc_auc_score(y_true, scores),
        "PR_AUC": average_precision_score(y_true, scores),
        "FPR": fpr,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


def evaluate_unseen_category():
    """Evaluate trained models on the untouched February 28 dataset."""
    data_file = Path("data/splits/validation.csv")
    model_dir = Path("models")
    results_dir = Path("results")

    results_dir.mkdir(exist_ok=True)

    if not data_file.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {data_file}"
        )

    print("Loading fitted preprocessing objects...")

    imputer, scaler, selected_features, original_features = (
        load_preprocessing_objects(model_dir)
    )

    print("Original features:", len(original_features))
    print("Selected features:", len(selected_features))

    models = {
        "Random Forest": "random_forest.pkl",
        "Linear SVM": "linear_svm.pkl",
        "Neural Network": "neural_network.pkl",
        "Gradient Boosting": "gradient_boosting.pkl"
    }

    loaded_models = {}

    for model_name, filename in models.items():
        model_path = model_dir / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        loaded_models[model_name] = joblib.load(model_path)

    # Store predictions and scores while processing the CSV in chunks.
    all_predictions = {
        name: [] for name in loaded_models
    }

    all_scores = {
        name: [] for name in loaded_models
    }

    all_labels = []

    total_records = 0

    print("\nProcessing February 28 validation dataset...")
    print("This may take some time.")

    chunk_size = 50000

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            data_file,
            chunksize=chunk_size,
            low_memory=False
        ),
        start=1
    ):
        if "Label" not in chunk.columns:
            raise ValueError(
                "The validation dataset has no Label column."
            )

        y = pd.to_numeric(
            chunk["Label"],
            errors="coerce"
        ).to_numpy()

        if np.isnan(y).any():
            raise ValueError(
                "Invalid or missing labels found in validation data."
            )

        y = y.astype(int)

        if not np.isin(y, [0, 1]).all():
            raise ValueError(
                "Expected binary labels: 0=Benign and 1=Attack."
            )

        X = prepare_features(
            chunk,
            imputer,
            scaler,
            selected_features,
            original_features
        )

        for model_name, model in loaded_models.items():

            predictions = model.predict(X)

            scores = get_prediction_scores(model, X)

            all_predictions[model_name].append(predictions)
            all_scores[model_name].append(scores)

        all_labels.append(y)

        total_records += len(chunk)

        print(
            f"Processed chunk {chunk_number}: "
            f"{total_records:,} records"
        )

    y_true = np.concatenate(all_labels)

    print("\nDataset processing completed.")

    print("Total records:", f"{total_records:,}")
    print("Benign records:", int(np.sum(y_true == 0)))
    print("Attack records:", int(np.sum(y_true == 1)))

    results = []

    print("\nUNSEEN CATEGORY EVALUATION")
    print("=" * 75)
    print("Attack category: Infilteration")
    print("Evaluation date: 28 February 2018")
    print("No retraining or threshold tuning performed.")

    for model_name in loaded_models:

        predictions = np.concatenate(
            all_predictions[model_name]
        )

        scores = np.concatenate(
            all_scores[model_name]
        )

        metrics = calculate_metrics(
            y_true,
            predictions,
            scores
        )

        metrics["Model"] = model_name

        results.append(metrics)

        print(f"\nMODEL: {model_name}")
        print("-" * 60)

        print(f"Accuracy:           {metrics['Accuracy']:.6f}")
        print(f"Precision:          {metrics['Precision']:.6f}")
        print(f"Recall:             {metrics['Recall']:.6f}")
        print(f"F1:                 {metrics['F1']:.6f}")
        print(f"Specificity:        {metrics['Specificity']:.6f}")
        print(
            f"Balanced Accuracy:  "
            f"{metrics['Balanced_Accuracy']:.6f}"
        )
        print(f"MCC:                {metrics['MCC']:.6f}")
        print(f"ROC-AUC:            {metrics['ROC_AUC']:.6f}")
        print(f"PR-AUC:             {metrics['PR_AUC']:.6f}")
        print(f"FPR:                {metrics['FPR']:.6f}")

        print(
            f"Confusion Matrix: TN={metrics['TN']}, "
            f"FP={metrics['FP']}, "
            f"FN={metrics['FN']}, "
            f"TP={metrics['TP']}"
        )

    results_df = pd.DataFrame(results)

    columns = [
        "Model",
        "Records",
        "Benign_Records",
        "Infilteration_Records",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Specificity",
        "Balanced_Accuracy",
        "MCC",
        "ROC_AUC",
        "PR_AUC",
        "FPR",
        "TN",
        "FP",
        "FN",
        "TP"
    ]

    results_df = results_df[columns]

    output_file = (
        results_dir / "unseen_category_evaluation.csv"
    )

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 75)
    print("UNSEEN CATEGORY FINAL SUMMARY")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nEvaluation completed successfully.")
    print("Saved:", output_file)


if __name__ == "__main__":
    evaluate_unseen_category()
