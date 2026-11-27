
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def prepare_features():
    """Fit preprocessing on development training data and transform validation data."""

    train_file = Path("data/samples/development_train.csv")
    validation_file = Path("data/samples/development_validation.csv")

    model_dir = Path("models")
    results_dir = Path("results")

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading development datasets...")

    train = pd.read_csv(train_file)
    validation = pd.read_csv(validation_file)

    # Preserve labels and metadata separately.
    y_train = train["Label"].to_numpy(dtype=np.int8)
    y_validation = validation["Label"].to_numpy(dtype=np.int8)

    validation_categories = validation[
        "Attack_Category"
    ].astype(str).to_numpy()

    validation_dates = validation[
        "Capture_Date"
    ].astype(str).to_numpy()

    # Exclude target and metadata columns from predictors.
    excluded_columns = {
        "Label",
        "Attack_Category",
        "Capture_Date"
    }

    feature_columns = [
        column for column in train.columns
        if column not in excluded_columns
    ]

    X_train = train[feature_columns].copy()
    X_validation = validation[feature_columns].copy()

    # Ensure all predictor columns are numeric.
    for column in feature_columns:
        X_train[column] = pd.to_numeric(
            X_train[column],
            errors="coerce"
        )

        X_validation[column] = pd.to_numeric(
            X_validation[column],
            errors="coerce"
        )

    # Replace infinite values with missing values.
    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_validation = X_validation.replace(
        [np.inf, -np.inf],
        np.nan
    )

    print("\nOriginal feature count:", len(feature_columns))

    # Fit imputer on training data only.
    print("\nFitting median imputer...")

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_train_imputed = imputer.fit_transform(X_train)

    X_validation_imputed = imputer.transform(X_validation)

    # Remove highly correlated features using training data only.
    print("\nChecking feature correlations...")

    correlation_matrix = pd.DataFrame(
        X_train_imputed,
        columns=feature_columns
    ).corr().abs()

    upper_triangle = correlation_matrix.where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1
        ).astype(bool)
    )

    columns_to_drop = [
        column
        for column in upper_triangle.columns
        if (upper_triangle[column] > 0.95).any()
    ]

    selected_features = [
        column
        for column in feature_columns
        if column not in columns_to_drop
    ]

    selected_indices = [
        feature_columns.index(column)
        for column in selected_features
    ]

    X_train_selected = X_train_imputed[:, selected_indices]

    X_validation_selected = X_validation_imputed[:, selected_indices]

    print("Features removed:", len(columns_to_drop))
    print("Selected features:", len(selected_features))

    # Fit scaler on training data only.
    print("\nFitting standard scaler...")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train_selected
    ).astype(np.float32)

    X_validation_scaled = scaler.transform(
        X_validation_selected
    ).astype(np.float32)

    # Save preprocessing objects.
    joblib.dump(
        imputer,
        model_dir / "imputer.pkl"
    )

    joblib.dump(
        scaler,
        model_dir / "scaler.pkl"
    )

    joblib.dump(
        selected_features,
        model_dir / "selected_features.pkl"
    )

    joblib.dump(
        feature_columns,
        model_dir / "original_features.pkl"
    )

    # Save prepared datasets and metadata.
    np.savez_compressed(
        results_dir / "development_features.npz",
        X_train=X_train_scaled,
        y_train=y_train,
        X_validation=X_validation_scaled,
        y_validation=y_validation,
        validation_categories=validation_categories,
        validation_dates=validation_dates
    )

    print("\n" + "=" * 60)
    print("FEATURE PREPARATION COMPLETED")
    print("=" * 60)

    print("Training shape:", X_train_scaled.shape)
    print("Validation shape:", X_validation_scaled.shape)

    print("Training labels:", np.bincount(y_train))
    print("Validation labels:", np.bincount(y_validation))

    print("Selected features:", len(selected_features))

    print("\nSaved preprocessing objects:")
    print(model_dir / "imputer.pkl")
    print(model_dir / "scaler.pkl")
    print(model_dir / "selected_features.pkl")
    print(model_dir / "original_features.pkl")

    print("\nSaved prepared data:")
    print(results_dir / "development_features.npz")


if __name__ == "__main__":
    prepare_features()
