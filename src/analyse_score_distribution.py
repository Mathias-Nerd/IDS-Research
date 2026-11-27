
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def analyse_score_distribution():
    """Compare model prediction scores for benign and attack traffic."""

    model_dir = Path("models")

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

    collected = {
        name: {0: [], 1: []}
        for name in models
    }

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

        for name, model in models.items():

            if name == "Linear SVM":
                scores = model.decision_function(X_scaled)
            else:
                scores = model.predict_proba(X_scaled)[:, 1]

            collected[name][0].append(scores[y == 0])
            collected[name][1].append(scores[y == 1])

    rows = []

    for name in models:
        benign = np.concatenate(collected[name][0])
        attack = np.concatenate(collected[name][1])

        rows.append({
            "Model": name,
            "Benign_Mean": np.mean(benign),
            "Attack_Mean": np.mean(attack),
            "Benign_Median": np.median(benign),
            "Attack_Median": np.median(attack),
            "Benign_95th_Percentile": np.percentile(
                benign, 95
            ),
            "Attack_95th_Percentile": np.percentile(
                attack, 95
            ),
            "Benign_99th_Percentile": np.percentile(
                benign, 99
            ),
            "Attack_99th_Percentile": np.percentile(
                attack, 99
            ),
        })

    report = pd.DataFrame(rows)

    output_file = Path("results/score_distribution.csv")
    report.to_csv(output_file, index=False)

    print("\nVALIDATION SCORE DISTRIBUTION")
    print(report.to_string(index=False))
    print(f"\nSaved to {output_file}")


if __name__ == "__main__":
    analyse_score_distribution()
