"""
Train models for the known-category temporal experiment.

The models are trained exclusively on the prepared temporal training sample.
Model configurations follow the original model comparison experiment.
"""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier


DATA_FILE = Path(
    "results/temporal_experiment/temporal_training_sample.npz"
)

MODEL_DIR = Path("models/temporal_experiment")
RESULTS_DIR = Path("results/temporal_experiment")

RANDOM_SEED = 42


def load_training_data():
    """Load the prepared temporal training sample."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Training sample not found: {DATA_FILE}"
        )

    data = np.load(DATA_FILE, allow_pickle=True)

    X_train = data["X_train"]
    y_train = data["y_train"]

    print("\nTEMPORAL TRAINING DATA")
    print("=" * 75)
    print(f"Records: {X_train.shape[0]:,}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Benign: {(y_train == 0).sum():,}")
    print(f"Attacks: {(y_train == 1).sum():,}")

    return X_train, y_train


def build_models():
    """Create the four classifiers using the established configurations."""
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=2,
            random_state=RANDOM_SEED,
            class_weight="balanced",
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            dual="auto",
            max_iter=10000,
            random_state=RANDOM_SEED,
            class_weight="balanced",
        ),

        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            batch_size=512,
            learning_rate_init=0.001,
            max_iter=50,
            early_stopping=True,
            random_state=RANDOM_SEED,
        ),

        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=31,
            learning_rate=0.1,
            early_stopping=True,
            random_state=RANDOM_SEED,
        ),
    }

    return models


def train_models(X_train, y_train):
    """Train all classifiers, save the models and record training times."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    models = build_models()
    training_results = []

    print("\nTEMPORAL MODEL TRAINING")
    print("=" * 75)

    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_time = time.time()

        model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time

        filename = name.lower().replace(" ", "_") + ".pkl"
        model_path = MODEL_DIR / filename

        joblib.dump(model, model_path)

        training_results.append({
            "Model": name,
            "Training_Time_Seconds": round(elapsed_time, 4),
            "Training_Records": len(y_train),
            "Features": X_train.shape[1],
            "Model_File": str(model_path),
        })

        print(f"Completed in {elapsed_time:.2f} seconds")
        print(f"Saved: {model_path}")

    results_df = pd.DataFrame(training_results)

    results_path = RESULTS_DIR / "temporal_training_times.csv"
    results_df.to_csv(results_path, index=False)

    print("\nTRAINING SUMMARY")
    print("=" * 75)
    print(results_df.to_string(index=False))

    print(f"\nTraining report saved: {results_path}")
    print("\nAll temporal models trained successfully.")


def main():
    """Run the temporal model training pipeline."""
    X_train, y_train = load_training_data()
    train_models(X_train, y_train)


if __name__ == "__main__":
    main()
