
from pathlib import Path
import time

import joblib
import numpy as np

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from threadpoolctl import threadpool_limits


def evaluate_training_model(model, X, y):
    """Calculate basic training-set classification metrics."""

    predictions = model.predict(X)

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        )
    }


def train_models():
    """Train and save four machine-learning models using prepared development data."""

    data_file = Path("results/development_features.npz")
    model_dir = Path("models")
    results_dir = Path("results")

    model_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    print("Loading prepared development data...")

    data = np.load(data_file)

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_validation = data["X_validation"]
    y_validation = data["y_validation"]

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=2,
            random_state=42,
            class_weight="balanced"
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            dual="auto",
            max_iter=10000,
            random_state=42,
            class_weight="balanced"
        ),

        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            batch_size=512,
            learning_rate_init=0.001,
            max_iter=50,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=7,
            random_state=42
        ),

        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=31,
            learning_rate=0.1,
            early_stopping=True,
            random_state=42
        )
    }

    results = []

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(f"TRAINING: {name}")
        print("=" * 60)

        start_time = time.time()

        try:
            with threadpool_limits(limits=2):
                model.fit(X_train, y_train)

            training_time = time.time() - start_time

            train_metrics = evaluate_training_model(
                model,
                X_train,
                y_train
            )

            validation_metrics = evaluate_training_model(
                model,
                X_validation,
                y_validation
            )

            filename = (
                name.lower()
                .replace(" ", "_")
                + ".pkl"
            )

            joblib.dump(
                model,
                model_dir / filename
            )

            results.append({
                "Model": name,
                "Training_Time_Seconds": training_time,
                "Training_Accuracy": train_metrics["Accuracy"],
                "Training_F1": train_metrics["F1"],
                "Validation_Accuracy": validation_metrics["Accuracy"],
                "Validation_Precision": validation_metrics["Precision"],
                "Validation_Recall": validation_metrics["Recall"],
                "Validation_F1": validation_metrics["F1"]
            })

            print(f"Training time: {training_time:.2f} seconds")
            print("Training metrics:", train_metrics)
            print("Validation metrics:", validation_metrics)
            print(f"Saved: models/{filename}")

        except Exception as error:
            print(f"ERROR training {name}: {error}")

    if not results:
        raise RuntimeError("No models were successfully trained.")

    report = results

    import pandas as pd

    report_df = pd.DataFrame(report)

    report_df.to_csv(
        results_dir / "development_training_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("MODEL TRAINING SUMMARY")
    print("=" * 70)

    print(report_df.to_string(index=False))

    print("\nTraining completed.")
    print("Summary saved to results/development_training_summary.csv")


if __name__ == "__main__":
    train_models()
