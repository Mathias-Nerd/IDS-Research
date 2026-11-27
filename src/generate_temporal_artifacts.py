
"""
Generate publication-ready figures and detailed error-analysis records
for the known-category temporal validation experiment.

All predictions are generated using the existing training-fitted
preprocessing artifacts and the four trained temporal models.
"""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc,
    average_precision_score,
)


VALIDATION_FILE = Path(
    "data/temporal_experiment/temporal_validation.csv.gz"
)

MODEL_DIR = Path("models/temporal_experiment")
RESULTS_DIR = Path("results/temporal_experiment")
FIGURE_DIR = RESULTS_DIR / "figures"
ERROR_DIR = RESULTS_DIR / "error_analysis"

CHUNK_SIZE = 50_000

MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "Linear SVM": "linear_svm.pkl",
    "Neural Network": "neural_network.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
}


def load_experiment_artifacts():
    """Load preprocessing artifacts and trained temporal classifiers."""
    imputer = joblib.load(MODEL_DIR / "temporal_imputer.pkl")
    scaler = joblib.load(MODEL_DIR / "temporal_scaler.pkl")

    original_features = joblib.load(
        MODEL_DIR / "temporal_original_features.pkl"
    )
    selected_features = joblib.load(
        MODEL_DIR / "temporal_selected_features.pkl"
    )

    models = {
        name: joblib.load(MODEL_DIR / filename)
        for name, filename in MODEL_FILES.items()
    }

    return (
        imputer,
        scaler,
        original_features,
        selected_features,
        models,
    )


def transform_chunk(
    chunk,
    original_features,
    selected_features,
    imputer,
    scaler,
):
    """Apply the training-fitted preprocessing pipeline to a data chunk."""
    features = chunk.reindex(columns=original_features).copy()

    for column in original_features:
        features[column] = pd.to_numeric(
            features[column], errors="coerce"
        )

    features = features.replace([np.inf, -np.inf], np.nan)

    X_imputed = imputer.transform(features)

    selected_indices = [
        original_features.index(feature)
        for feature in selected_features
    ]

    X_selected = X_imputed[:, selected_indices]

    return scaler.transform(X_selected)


def get_attack_scores(model, X):
    """Extract continuous scores for the positive attack class."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)


def collect_predictions(
    imputer,
    scaler,
    original_features,
    selected_features,
    models,
):
    """Generate and retain predictions for every temporal validation record."""
    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    collected = {
        "True_Label": [],
        "Attack_Category": [],
        "Capture_Date": [],
    }

    for name in models:
        key = name.replace(" ", "_")
        collected[f"{key}_Prediction"] = []
        collected[f"{key}_Score"] = []

    total_records = 0
    start_time = time.time()

    print("\nGENERATING TEMPORAL VALIDATION PREDICTIONS")
    print("=" * 75)

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            VALIDATION_FILE,
            compression="gzip",
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        X = transform_chunk(
            chunk,
            original_features,
            selected_features,
            imputer,
            scaler,
        )

        collected["True_Label"].append(
            pd.to_numeric(
                chunk["Label"], errors="coerce"
            ).to_numpy(dtype=np.int8)
        )

        collected["Attack_Category"].append(
            chunk["Attack_Category"].astype(str).to_numpy()
        )

        collected["Capture_Date"].append(
            chunk["Capture_Date"].astype(str).to_numpy()
        )

        for name, model in models.items():
            key = name.replace(" ", "_")

            collected[f"{key}_Prediction"].append(
                model.predict(X).astype(np.int8)
            )

            collected[f"{key}_Score"].append(
                get_attack_scores(model, X).astype(np.float32)
            )

        total_records += len(chunk)

        print(
            f"Chunk {chunk_number}: "
            f"{total_records:,} records processed"
        )

    for key in collected:
        collected[key] = np.concatenate(collected[key])

    print(f"\nTotal records: {total_records:,}")
    print(f"Prediction generation time: {time.time() - start_time:.2f}s")

    return pd.DataFrame(collected)


def save_predictions(predictions):
    """Save all validation labels, model predictions and model scores."""
    output_file = (
        RESULTS_DIR / "temporal_validation_predictions.csv.gz"
    )

    predictions.to_csv(
        output_file,
        index=False,
        compression="gzip",
    )

    print(f"\nSaved complete predictions: {output_file}")


def generate_confusion_matrices(predictions):
    """Save a confusion matrix table and figure for each model."""
    print("\nGENERATING CONFUSION MATRICES")
    print("=" * 75)

    y_true = predictions["True_Label"]
    summary = []

    for name in MODEL_FILES:
        key = name.replace(" ", "_")
        y_pred = predictions[f"{key}_Prediction"]

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )

        tn, fp, fn, tp = matrix.ravel()

        matrix_df = pd.DataFrame(
            matrix,
            index=["Actual Benign", "Actual Attack"],
            columns=["Predicted Benign", "Predicted Attack"],
        )

        matrix_file = ERROR_DIR / (
            f"confusion_matrix_{key.lower()}.csv"
        )
        matrix_df.to_csv(matrix_file)

        fig, ax = plt.subplots(figsize=(7, 6))

        image = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(image, ax=ax)

        ax.set(
            title=f"{name} - Temporal Validation Confusion Matrix",
            xlabel="Predicted Class",
            ylabel="Actual Class",
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Benign", "Attack"],
            yticklabels=["Benign", "Attack"],
        )

        threshold = matrix.max() / 2

        for row in range(2):
            for column in range(2):
                ax.text(
                    column,
                    row,
                    f"{matrix[row, column]:,}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if matrix[row, column] > threshold
                        else "black"
                    ),
                    fontsize=12,
                )

        fig.tight_layout()

        figure_file = FIGURE_DIR / (
            f"confusion_matrix_{key.lower()}.png"
        )

        fig.savefig(figure_file, dpi=300, bbox_inches="tight")
        plt.close(fig)

        summary.append({
            "Model": name,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

        print(f"{name}: {figure_file}")

    pd.DataFrame(summary).to_csv(
        ERROR_DIR / "confusion_matrix_summary.csv",
        index=False,
    )


def generate_roc_curve(predictions):
    """Generate a combined ROC curve for all four classifiers."""
    y_true = predictions["True_Label"]

    fig, ax = plt.subplots(figsize=(8, 7))

    for name in MODEL_FILES:
        key = name.replace(" ", "_")
        scores = predictions[f"{key}_Score"]

        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {roc_auc:.4f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    ax.set(
        title="ROC Curves - Temporal Validation",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    output = FIGURE_DIR / "temporal_roc_curves.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved ROC curve: {output}")


def generate_precision_recall_curve(predictions):
    """Generate a combined precision-recall curve for all classifiers."""
    y_true = predictions["True_Label"]

    fig, ax = plt.subplots(figsize=(8, 7))

    for name in MODEL_FILES:
        key = name.replace(" ", "_")
        scores = predictions[f"{key}_Score"]

        precision, recall, _ = precision_recall_curve(
            y_true, scores
        )

        pr_auc = average_precision_score(y_true, scores)

        ax.plot(
            recall,
            precision,
            label=f"{name} (AP = {pr_auc:.4f})",
        )

    prevalence = np.mean(y_true)

    ax.axhline(
        prevalence,
        linestyle="--",
        label=f"Attack prevalence = {prevalence:.4f}",
    )

    ax.set(
        title="Precision-Recall Curves - Temporal Validation",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )

    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    output = FIGURE_DIR / "temporal_precision_recall_curves.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved precision-recall curve: {output}")


def generate_score_distributions(predictions):
    """Plot attack-score distributions for benign and attack records."""
    y_true = predictions["True_Label"].to_numpy()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
    )

    for ax, name in zip(axes.flat, MODEL_FILES):
        key = name.replace(" ", "_")
        scores = predictions[f"{key}_Score"].to_numpy()

        benign_scores = scores[y_true == 0]
        attack_scores = scores[y_true == 1]

        ax.hist(
            benign_scores,
            bins=50,
            density=True,
            alpha=0.6,
            label="Benign",
        )

        ax.hist(
            attack_scores,
            bins=50,
            density=True,
            alpha=0.6,
            label="Attack",
        )

        ax.set(
            title=name,
            xlabel="Model attack score",
            ylabel="Density",
        )

        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Prediction Score Distributions - Temporal Validation"
    )

    fig.tight_layout()

    output = FIGURE_DIR / "temporal_score_distributions.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved score distributions: {output}")


def generate_random_forest_error_analysis(predictions):
    """Save Random Forest false positives and false negatives."""
    key = "Random_Forest"

    y_true = predictions["True_Label"].to_numpy()
    y_pred = predictions[f"{key}_Prediction"].to_numpy()
    scores = predictions[f"{key}_Score"].to_numpy()

    false_positive_mask = (y_true == 0) & (y_pred == 1)
    false_negative_mask = (y_true == 1) & (y_pred == 0)

    metadata = predictions[
        ["Attack_Category", "Capture_Date"]
    ].copy()

    metadata["True_Label"] = y_true
    metadata["Predicted_Label"] = y_pred
    metadata["Attack_Score"] = scores

    false_positives = metadata.loc[
        false_positive_mask
    ].copy()

    false_negatives = metadata.loc[
        false_negative_mask
    ].copy()

    false_positives.to_csv(
        ERROR_DIR / "random_forest_false_positives.csv",
        index=False,
    )

    false_negatives.to_csv(
        ERROR_DIR / "random_forest_false_negatives.csv",
        index=False,
    )

    print("\nRANDOM FOREST ERROR ANALYSIS")
    print("=" * 75)
    print(f"False positives: {len(false_positives):,}")
    print(f"False negatives: {len(false_negatives):,}")

    error_rows = []

    for category in sorted(metadata["Attack_Category"].unique()):
        category_mask = metadata["Attack_Category"] == category

        category_tp = int(
            np.sum(
                category_mask
                & (y_true == 1)
                & (y_pred == 1)
            )
        )

        category_fn = int(
            np.sum(
                category_mask
                & (y_true == 1)
                & (y_pred == 0)
            )
        )

        category_fp = int(
            np.sum(
                category_mask
                & (y_true == 0)
                & (y_pred == 1)
            )
        )

        error_rows.append({
            "Attack_Category": category,
            "Records": int(category_mask.sum()),
            "True_Positive": category_tp,
            "False_Negative": category_fn,
            "False_Positive": category_fp,
        })

    error_df = pd.DataFrame(error_rows)

    error_df.to_csv(
        ERROR_DIR / "random_forest_errors_by_category.csv",
        index=False,
    )

    print("\nERRORS BY CATEGORY")
    print(error_df.to_string(index=False))


def main():
    """Generate all temporal validation figures and error-analysis files."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    ERROR_DIR.mkdir(parents=True, exist_ok=True)

    artifacts = load_experiment_artifacts()

    predictions = collect_predictions(*artifacts)

    save_predictions(predictions)
    generate_confusion_matrices(predictions)
    generate_roc_curve(predictions)
    generate_precision_recall_curve(predictions)
    generate_score_distributions(predictions)
    generate_random_forest_error_analysis(predictions)

    print("\nTEMPORAL ARTIFACT GENERATION COMPLETED")
    print("=" * 75)
    print(f"Figures: {FIGURE_DIR}")
    print(f"Error analysis: {ERROR_DIR}")


if __name__ == "__main__":
    main()
