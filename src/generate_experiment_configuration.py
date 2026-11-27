"""
Generate a reproducibility configuration for the IDS experiments.

The report records dataset partitions, preprocessing settings,
sampling parameters, model configurations, and software versions.
"""

from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd
import sklearn


def generate_configuration():
    """Create and save the experiment configuration as JSON."""

    output_dir = Path("results/temporal_experiment")
    output_dir.mkdir(parents=True, exist_ok=True)

    configuration = {
        "project": "Intrusion Detection System Using Machine Learning",
        "dataset": "CSE-CIC-IDS2018",

        "experiment": {
            "name": "Known-category temporal evaluation",
            "training_dates": [
                "2018-02-14",
                "2018-02-15",
                "2018-02-16",
                "2018-02-20",
                "2018-02-21",
                "2018-02-22",
            ],
            "validation_dates": [
                "2018-02-23",
            ],
            "training_records": 13191622,
            "validation_records": 1048575,
        },

        "preprocessing": {
            "original_features": 78,
            "selected_features": 54,
            "removed_features": 24,
            "imputation": "Median",
            "feature_selection": "Correlation-based",
            "correlation_threshold": 0.95,
            "scaling": "StandardScaler",
            "fit_data": "Temporal training sample only",
        },

        "sampling": {
            "method": "Category-stratified reservoir sampling",
            "benign_limit": 120000,
            "attack_category_limit": 10000,
            "random_seed": 42,
            "actual_sample_size": 202092,
        },

        "models": {
            "Random Forest": {
                "n_estimators": 100,
                "max_depth": 20,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "Linear SVM": {
                "C": 1.0,
                "max_iter": 10000,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "Neural Network": {
                "hidden_layer_sizes": [64, 32],
                "activation": "relu",
                "solver": "adam",
                "batch_size": 512,
                "learning_rate_init": 0.001,
                "max_iter": 50,
                "early_stopping": True,
                "random_state": 42,
            },
            "Gradient Boosting": {
                "max_iter": 100,
                "max_leaf_nodes": 31,
                "learning_rate": 0.1,
                "early_stopping": True,
                "random_state": 42,
            },
        },

        "evaluation": {
            "classification_threshold": 0.5,
            "threshold_tuned_on_test": False,
            "metrics": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "Specificity",
                "Balanced Accuracy",
                "MCC",
                "ROC-AUC",
                "PR-AUC",
            ],
        },

        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    output_file = output_dir / "experiment_configuration.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(configuration, file, indent=4)

    print("EXPERIMENT CONFIGURATION SAVED")
    print("=" * 65)
    print(output_file)
    print()
    print(json.dumps(configuration["software"], indent=4))


if __name__ == "__main__":
    generate_configuration()
