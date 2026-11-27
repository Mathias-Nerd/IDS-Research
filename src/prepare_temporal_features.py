
"""
Prepare features for the separate known-category temporal experiment.

Only temporal_train.csv.gz is used to:
1. Draw a reproducible, category-stratified training sample.
2. Fit the median imputer.
3. Perform correlation-based feature selection.
4. Fit the standard scaler.

The temporal validation dataset is never read by this script.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


TRAIN_FILE = Path(
    "data/temporal_experiment/temporal_train.csv.gz"
)

MODEL_DIR = Path("models/temporal_experiment")
RESULTS_DIR = Path("results/temporal_experiment")

CHUNK_SIZE = 50_000
RANDOM_SEED = 42
CORRELATION_THRESHOLD = 0.95

# Sampling limits, applied separately to each attack category.
SAMPLE_LIMITS = {
    "Benign": 120_000,
}

DEFAULT_ATTACK_LIMIT = 10_000


def load_original_features():
    """Load the numeric feature names established in the original pipeline."""
    path = Path("models/original_features.pkl")

    if not path.exists():
        raise FileNotFoundError(f"Feature definition missing: {path}")

    return list(joblib.load(path))


def get_sample_limit(category):
    """Return the maximum number of sampled records for a category."""
    if category == "Benign":
        return SAMPLE_LIMITS["Benign"]

    return DEFAULT_ATTACK_LIMIT


def update_reservoirs(chunk, original_features, reservoirs, rng):
    """Update category-specific uniform random-priority sample reservoirs."""
    labels = chunk["Attack_Category"].astype(str)

    feature_data = chunk.reindex(columns=original_features).copy()

    for column in original_features:
        feature_data[column] = pd.to_numeric(
            feature_data[column],
            errors="coerce",
        )

    feature_data = feature_data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    feature_data["Label"] = pd.to_numeric(
        chunk["Label"],
        errors="coerce",
    ).astype("int8").to_numpy()

    feature_data["Attack_Category"] = labels.to_numpy()

    feature_data["Capture_Date"] = (
        chunk["Capture_Date"].astype(str).to_numpy()
    )

    feature_data["_priority"] = rng.random(len(feature_data))

    for category in labels.unique():
        category_rows = feature_data.loc[
            labels.to_numpy() == category
        ].copy()

        if category_rows.empty:
            continue

        limit = get_sample_limit(category)

        if category in reservoirs:
            combined = pd.concat(
                [reservoirs[category], category_rows],
                ignore_index=True,
            )
        else:
            combined = category_rows

        reservoirs[category] = (
            combined.nsmallest(limit, "_priority")
            .reset_index(drop=True)
        )


def select_features_by_correlation(X, feature_names):
    """Remove highly correlated features using training-sample correlations."""
    frame = pd.DataFrame(X, columns=feature_names)

    correlation = frame.corr().abs()

    selected = []
    removed = []

    for feature in feature_names:
        should_remove = False

        for previous_feature in selected:
            value = correlation.loc[feature, previous_feature]

            if pd.notna(value) and value > CORRELATION_THRESHOLD:
                should_remove = True
                break

        if should_remove:
            removed.append(feature)
        else:
            selected.append(feature)

    return selected, removed


def prepare_temporal_features():
    """Sample training data and fit the temporal experiment preprocessor."""
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Temporal training file missing: {TRAIN_FILE}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    original_features = load_original_features()

    rng = np.random.default_rng(RANDOM_SEED)
    reservoirs = {}

    print("\nTEMPORAL TRAINING FEATURE PREPARATION")
    print("=" * 75)
    print(f"Training file: {TRAIN_FILE}")
    print(f"Original features: {len(original_features)}")
    print(f"Chunk size: {CHUNK_SIZE:,}")
    print("Reading training data only...")

    total_rows = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            TRAIN_FILE,
            compression="gzip",
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        total_rows += len(chunk)

        update_reservoirs(
            chunk,
            original_features,
            reservoirs,
            rng,
        )

        if chunk_number % 20 == 0:
            print(
                f"  Processed approximately "
                f"{total_rows:,} training records"
            )

    print(f"\nTotal training records scanned: {total_rows:,}")

    # Combine the category-specific reservoirs.
    sample = pd.concat(
        list(reservoirs.values()),
        ignore_index=True,
    )

    sample = sample.drop(columns=["_priority"])

    print("\nTRAINING SAMPLE DISTRIBUTION")
    print("=" * 75)

    sample_counts = (
        sample["Attack_Category"]
        .value_counts()
        .sort_index()
    )

    print(sample_counts.to_string())
    print(f"\nTotal sampled records: {len(sample):,}")

    # Preserve the training sample and its metadata for model training.
    sample_features = sample[original_features].copy()

    y_train = sample["Label"].to_numpy(dtype=np.int8)
    categories = sample["Attack_Category"].to_numpy(dtype=str)
    dates = sample["Capture_Date"].to_numpy(dtype=str)

    print("\nFITTING MEDIAN IMPUTER")
    print("=" * 75)

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True,
    )

    X_imputed = imputer.fit_transform(sample_features)

    print("Imputer fitted using the training sample.")

    print("\nCORRELATION-BASED FEATURE SELECTION")
    print("=" * 75)

    selected_features, removed_features = (
        select_features_by_correlation(
            X_imputed,
            original_features,
        )
    )

    print(f"Original features: {len(original_features)}")
    print(f"Removed features:  {len(removed_features)}")
    print(f"Selected features: {len(selected_features)}")

    selected_indices = [
        original_features.index(feature)
        for feature in selected_features
    ]

    X_selected = X_imputed[:, selected_indices]

    print("\nFITTING STANDARD SCALER")
    print("=" * 75)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    print("Scaler fitted using the training sample.")

    # Save the temporal experiment's preprocessing objects separately.
    joblib.dump(
        imputer,
        MODEL_DIR / "temporal_imputer.pkl",
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "temporal_scaler.pkl",
    )

    joblib.dump(
        original_features,
        MODEL_DIR / "temporal_original_features.pkl",
    )

    joblib.dump(
        selected_features,
        MODEL_DIR / "temporal_selected_features.pkl",
    )

    # Save the transformed sample for subsequent model training.
    np.savez_compressed(
        RESULTS_DIR / "temporal_training_sample.npz",
        X_train=X_scaled.astype(np.float32),
        y_train=y_train,
        training_categories=categories,
        training_dates=dates,
    )

    # Save the feature selection audit.
    feature_audit = pd.DataFrame({
        "Feature": original_features,
        "Selected": [
            feature in selected_features
            for feature in original_features
        ],
    })

    feature_audit.to_csv(
        RESULTS_DIR / "temporal_feature_selection_audit.csv",
        index=False,
    )

    # Save the sampling distribution.
    sample_counts.rename("Records").reset_index(
        names="Attack_Category"
    ).to_csv(
        RESULTS_DIR / "temporal_training_sample_counts.csv",
        index=False,
    )

    print("\nPREPROCESSING SUMMARY")
    print("=" * 75)
    print(f"Training records scanned: {total_rows:,}")
    print(f"Training sample size:     {len(sample):,}")
    print(f"Original features:        {len(original_features)}")
    print(f"Removed features:         {len(removed_features)}")
    print(f"Selected features:        {len(selected_features)}")

    print("\nSAVED FILES")
    print(f"Imputer: {MODEL_DIR / 'temporal_imputer.pkl'}")
    print(f"Scaler: {MODEL_DIR / 'temporal_scaler.pkl'}")
    print(f"Selected features: {MODEL_DIR / 'temporal_selected_features.pkl'}")
    print(
        f"Training sample: "
        f"{RESULTS_DIR / 'temporal_training_sample.npz'}"
    )

    print("\nTemporal preprocessing completed successfully.")


if __name__ == "__main__":
    prepare_temporal_features()
