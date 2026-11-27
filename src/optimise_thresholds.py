
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def find_best_threshold(y_true, y_score, max_fpr=0.01):
    """Find the highest-recall threshold within the FPR constraint."""

    # Sort scores in descending order.
    order = np.argsort(-y_score)

    sorted_scores = y_score[order]
    sorted_labels = y_true[order]

    # Cumulative true positives and false positives.
    cumulative_tp = np.cumsum(sorted_labels == 1)
    cumulative_fp = np.cumsum(sorted_labels == 0)

    total_positive = np.sum(y_true == 1)
    total_negative = np.sum(y_true == 0)

    # Evaluate only at the end of groups with equal scores.
    group_ends = np.r_[
        np.flatnonzero(np.diff(sorted_scores) != 0),
        len(sorted_scores) - 1
    ]

    tp = cumulative_tp[group_ends]
    fp = cumulative_fp[group_ends]

    recall = tp / total_positive
    fpr = fp / total_negative

    valid = np.flatnonzero(fpr <= max_fpr)

    if len(valid) == 0:
        return None

    # Highest recall; ties use fewer false positives.
    best = valid[
        np.lexsort((fp[valid], -recall[valid]))[0]
    ]

    threshold = sorted_scores[group_ends[best]]

    precision = (
        tp[best] / (tp[best] + fp[best])
        if tp[best] + fp[best] else 0
    )

    return {
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall[best],
        "FPR": fpr[best],
        "False_Positives": int(fp[best]),
        "True_Positives": int(tp[best]),
        "True_Negatives": int(total_negative - fp[best]),
        "False_Negatives": int(total_positive - tp[best]),
    }


def optimise_thresholds():
    """Optimise model thresholds using validation data only."""

    model_dir = Path("models")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    max_fpr = 0.01

    imputer = joblib.load(model_dir / "imputer.pkl")
    scaler = joblib.load(model_dir / "scaler.pkl")
    selected_features = joblib.load(
        model_dir / "selected_features.pkl"
    )

    models = {
        "Random Forest": joblib.load(
            model_dir / "random_forest.pkl"
        ),
        "Linear SVM": joblib.load(
            model_dir / "linear_svm.pkl"
        ),
        "Neural Network": joblib.load(
            model_dir / "neural_network.pkl"
        ),
        "Gradient Boosting": joblib.load(
            model_dir / "gradient_boosting.pkl"
        ),
    }

    labels = []
    scores = {name: [] for name in models}

    print("Generating validation scores...", flush=True)

    for chunk in pd.read_csv(
        "data/splits/validation.csv",
        chunksize=25000
    ):
        y = chunk["Label"].astype("int8").to_numpy()

        X = chunk.drop(columns=["Label"])
        X = X.replace([np.inf, -np.inf], np.nan)

        X_imputed = imputer.transform(X)

        X_selected = pd.DataFrame(
            X_imputed,
            columns=X.columns
        )[selected_features]

        X_scaled = scaler.transform(X_selected)

        labels.append(y)

        for name, model in models.items():
            if name == "Linear SVM":
                prediction_scores = model.decision_function(
                    X_scaled
                )
            else:
                prediction_scores = model.predict_proba(
                    X_scaled
                )[:, 1]

            scores[name].append(prediction_scores)

    y_true = np.concatenate(labels)

    reports = []

    for name in models:
        print(f"\nOptimising {name}...", flush=True)

        y_score = np.concatenate(scores[name])

        result = find_best_threshold(
            y_true,
            y_score,
            max_fpr=max_fpr
        )

        if result is None:
            print("No threshold satisfies the FPR constraint.")
            continue

        result["Model"] = name
        reports.append(result)

        print(pd.Series(result).to_string())

    if reports:
        report = pd.DataFrame(reports)

        columns = [
            "Model",
            "Threshold",
            "Precision",
            "Recall",
            "FPR",
            "False_Positives",
            "True_Positives",
            "True_Negatives",
            "False_Negatives",
        ]

        report = report[columns]

        output_file = results_dir / "selected_thresholds.csv"
        report.to_csv(output_file, index=False)

        print("\nFINAL VALIDATION THRESHOLD REPORT")
        print(report.to_string(index=False))
        print(f"\nSaved to {output_file}")


if __name__ == "__main__":
    optimise_thresholds()
