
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


def get_prediction_scores(model, X):
    """Return continuous prediction scores for the positive attack class."""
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

    specificity = tn / (tn + fp) if (tn + fp) else 0
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0

    return {
        "Records": len(y_true),
        "Benign_Records": int(np.sum(y_true == 0)),
        "Attack_Records": int(np.sum(y_true == 1)),
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "Specificity": specificity,
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true,
            predictions
        ),
        "MCC": matthews_corrcoef(
            y_true,
            predictions
        ),
        "ROC_AUC": roc_auc_score(
            y_true,
            scores
        ),
        "PR_AUC": average_precision_score(
            y_true,
            scores
        ),
        "FPR": false_positive_rate,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


def evaluate_models():
    """Evaluate all trained models on the development validation dataset."""
    results_dir = Path("results")
    model_dir = Path("models")

    data_file = results_dir / "development_features.npz"

    if not data_file.exists():
        raise FileNotFoundError(
            f"Development data not found: {data_file}"
        )

    print("Loading prepared development data...")

    # Required because validation_categories contains string objects.
    data = np.load(
        data_file,
        allow_pickle=True
    )

    X_validation = data["X_validation"]
    y_validation = data["y_validation"]
    categories = data["validation_categories"]

    models = {
        "Random Forest": "random_forest.pkl",
        "Linear SVM": "linear_svm.pkl",
        "Neural Network": "neural_network.pkl",
        "Gradient Boosting": "gradient_boosting.pkl"
    }

    overall_results = []
    category_results = []
    score_distribution_results = []

    print("\nCOMPREHENSIVE DEVELOPMENT VALIDATION")
    print("=" * 75)

    for model_name, filename in models.items():

        print(f"\nEvaluating: {model_name}")

        model_path = model_dir / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        model = joblib.load(model_path)

        predictions = model.predict(X_validation)

        scores = get_prediction_scores(
            model,
            X_validation
        )

        metrics = calculate_metrics(
            y_validation,
            predictions,
            scores
        )

        metrics["Model"] = model_name
        overall_results.append(metrics)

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

        # Evaluate detection performance for each attack category.
        attack_categories = sorted(
            np.unique(categories[y_validation == 1])
        )

        for category in attack_categories:

            category_mask = (
                (categories == category) &
                (y_validation == 1)
            )

            category_actual = y_validation[category_mask]
            category_predictions = predictions[category_mask]

            detected = int(
                np.sum(category_predictions == 1)
            )

            missed = int(
                np.sum(category_predictions == 0)
            )

            support = len(category_actual)

            category_results.append({
                "Model": model_name,
                "Attack_Category": str(category),
                "Support": support,
                "Detected": detected,
                "Missed": missed,
                "Recall": (
                    detected / support if support else 0
                )
            })

        # Compare model scores for benign and attack traffic.
        for label, label_name in [
            (0, "Benign"),
            (1, "Attack")
        ]:

            class_scores = scores[y_validation == label]

            score_distribution_results.append({
                "Model": model_name,
                "Class": label_name,
                "Count": len(class_scores),
                "Mean": np.mean(class_scores),
                "Median": np.median(class_scores),
                "Std": np.std(class_scores),
                "5th_Percentile": np.percentile(
                    class_scores, 5
                ),
                "95th_Percentile": np.percentile(
                    class_scores, 95
                ),
                "99th_Percentile": np.percentile(
                    class_scores, 99
                )
            })

    # Save overall evaluation results.
    overall_df = pd.DataFrame(overall_results)

    display_columns = [
        "Model",
        "Records",
        "Benign_Records",
        "Attack_Records",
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

    overall_df = overall_df[display_columns]

    overall_df.to_csv(
        results_dir / "development_evaluation_summary.csv",
        index=False
    )

    # Save attack-category evaluation.
    category_df = pd.DataFrame(category_results)

    category_df.to_csv(
        results_dir / "development_category_recall.csv",
        index=False
    )

    # Save score distributions.
    score_df = pd.DataFrame(score_distribution_results)

    score_df.to_csv(
        results_dir / "development_score_distributions.csv",
        index=False
    )

    # Display overall results.
    print("\n" + "=" * 75)
    print("FINAL DEVELOPMENT EVALUATION SUMMARY")
    print("=" * 75)

    print(
        overall_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    # Display category-level results.
    print("\nATTACK CATEGORY RECALL")
    print("=" * 75)

    print(
        category_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nSCORE DISTRIBUTIONS")
    print("=" * 75)

    print(
        score_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nEvaluation completed successfully.")

    print("\nFiles saved:")
    print(
        "results/development_evaluation_summary.csv"
    )
    print(
        "results/development_category_recall.csv"
    )
    print(
        "results/development_score_distributions.csv"
    )


if __name__ == "__main__":
    evaluate_models()
