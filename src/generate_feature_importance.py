
"""
Generate Random Forest feature-importance results for the temporal experiment.

Importance is calculated using the model's mean decrease in impurity.
The complete ranking and a publication-quality figure are saved.
"""

from pathlib import Path

import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


MODEL_FILE = Path(
    "models/temporal_experiment/random_forest.pkl"
)

FEATURE_FILE = Path(
    "models/temporal_experiment/temporal_selected_features.pkl"
)

RESULTS_DIR = Path("results/temporal_experiment")
FIGURE_DIR = RESULTS_DIR / "figures"


def load_model_and_features():
    """Load the trained Random Forest and its selected feature names."""
    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(FEATURE_FILE)

    model = joblib.load(MODEL_FILE)
    features = joblib.load(FEATURE_FILE)

    if len(features) != len(model.feature_importances_):
        raise ValueError(
            "Feature names do not match the model's importance values."
        )

    return model, features


def create_importance_table(model, features):
    """Create a descending ranking of Random Forest feature importance."""
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_,
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False,
    ).reset_index(drop=True)

    importance_df.insert(
        0,
        "Rank",
        range(1, len(importance_df) + 1),
    )

    return importance_df


def save_importance_table(importance_df):
    """Save the complete feature-importance ranking as CSV."""
    output_file = (
        RESULTS_DIR / "random_forest_feature_importance.csv"
    )

    importance_df.to_csv(output_file, index=False)

    print(f"Saved complete ranking: {output_file}")


def generate_importance_chart(importance_df):
    """Generate a horizontal bar chart of the 20 most important features."""
    top_features = importance_df.head(20).sort_values(
        "Importance",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        top_features["Feature"],
        top_features["Importance"],
    )

    ax.set(
        title="Random Forest Feature Importance",
        xlabel="Mean Decrease in Impurity",
        ylabel="Network Flow Feature",
    )

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    output_file = (
        FIGURE_DIR / "random_forest_feature_importance.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved feature-importance chart: {output_file}")


def main():
    """Generate and save the temporal Random Forest importance analysis."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    model, features = load_model_and_features()

    importance_df = create_importance_table(model, features)

    save_importance_table(importance_df)
    generate_importance_chart(importance_df)

    print("\nTOP 20 FEATURES")
    print("=" * 75)

    print(
        importance_df.head(20).to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}",
        )
    )

    print("\nFeature importance analysis completed.")


if __name__ == "__main__":
    main()
