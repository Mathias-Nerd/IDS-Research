"""
Benchmark the offline IDS prototype using a fixed temporal validation batch.

Measures:
- Model loading time.
- Preprocessing time.
- Model inference time.
- Inference throughput.
- Saved model size.
- Approximate peak process memory.

No model is retrained or modified.
"""

from pathlib import Path
import resource
import time

import joblib
import numpy as np
import pandas as pd


VALIDATION_FILE = Path(
    "data/temporal_experiment/temporal_validation.csv.gz"
)

MODEL_DIR = Path("models/temporal_experiment")
RESULTS_DIR = Path("results/temporal_experiment")

BATCH_SIZE = 100_000
WARMUP_SIZE = 1_000

MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "Linear SVM": "linear_svm.pkl",
    "Neural Network": "neural_network.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
}


def get_peak_memory_mb():
    """Return the process maximum resident set size in megabytes."""
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak_kb / 1024


def load_validation_batch():
    """Load a fixed batch of records from temporal validation data."""
    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    start = time.perf_counter()

    data = pd.read_csv(
        VALIDATION_FILE,
        compression="gzip",
        nrows=BATCH_SIZE,
        low_memory=False,
    )

    elapsed = time.perf_counter() - start

    if len(data) != BATCH_SIZE:
        raise ValueError(
            f"Expected {BATCH_SIZE:,} records, "
            f"but loaded {len(data):,}."
        )

    return data, elapsed


def preprocess_batch(data):
    """Transform validation records using saved temporal preprocessing."""
    imputer_path = MODEL_DIR / "temporal_imputer.pkl"
    scaler_path = MODEL_DIR / "temporal_scaler.pkl"
    original_features_path = (
        MODEL_DIR / "temporal_original_features.pkl"
    )
    selected_features_path = (
        MODEL_DIR / "temporal_selected_features.pkl"
    )

    required_files = [
        imputer_path,
        scaler_path,
        original_features_path,
        selected_features_path,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(path)

    original_features = joblib.load(original_features_path)
    selected_features = joblib.load(selected_features_path)
    imputer = joblib.load(imputer_path)
    scaler = joblib.load(scaler_path)

    start = time.perf_counter()

    X = data.reindex(columns=original_features).copy()

    for column in original_features:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X_imputed = imputer.transform(X)

    selected_indices = [
        original_features.index(feature)
        for feature in selected_features
    ]

    X_selected = X_imputed[:, selected_indices]
    X_scaled = scaler.transform(X_selected)

    elapsed = time.perf_counter() - start

    return X_scaled.astype(np.float32), elapsed


def benchmark_models(X):
    """Measure prediction time and throughput for each saved model."""
    results = []

    for model_name, filename in MODEL_FILES.items():
        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        load_start = time.perf_counter()
        model = joblib.load(model_path)
        load_time = time.perf_counter() - load_start

        # Warm-up to reduce first-call overhead.
        model.predict(X[:WARMUP_SIZE])

        start = time.perf_counter()
        predictions = model.predict(X)
        inference_time = time.perf_counter() - start

        if len(predictions) != len(X):
            raise RuntimeError(
                f"{model_name} returned an unexpected prediction count."
            )

        throughput = len(X) / inference_time

        model_size_mb = (
            model_path.stat().st_size / (1024 * 1024)
        )

        results.append({
            "Model": model_name,
            "Records": len(X),
            "Model_Load_Time_Seconds": load_time,
            "Inference_Time_Seconds": inference_time,
            "Throughput_Records_Per_Second": throughput,
            "Model_Size_MB": model_size_mb,
            "Predicted_Attacks": int(
                np.count_nonzero(predictions)
            ),
        })

        print(f"\n{model_name}")
        print("-" * 60)
        print(f"Model loading time: {load_time:.4f} seconds")
        print(f"Inference time:     {inference_time:.4f} seconds")
        print(f"Throughput:         {throughput:,.2f} records/second")
        print(f"Model size:         {model_size_mb:.2f} MB")
        print(
            "Predicted attacks: "
            f"{np.count_nonzero(predictions):,}"
        )

        del model
        del predictions

    return pd.DataFrame(results)


def run_benchmark():
    """Run and save the complete prototype performance benchmark."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nIDS PROTOTYPE PERFORMANCE BENCHMARK")
    print("=" * 75)
    print(f"Batch size: {BATCH_SIZE:,}")
    print("Dataset: 23 February 2018 temporal validation")
    print("Models: Four previously trained models")

    data, loading_time = load_validation_batch()

    print(f"\nData loading time: {loading_time:.4f} seconds")
    print(f"Records loaded: {len(data):,}")

    X, preprocessing_time = preprocess_batch(data)

    print(f"Preprocessing time: {preprocessing_time:.4f} seconds")
    print(f"Transformed feature matrix: {X.shape}")

    model_results = benchmark_models(X)

    peak_memory = get_peak_memory_mb()

    model_results["Data_Loading_Time_Seconds"] = loading_time
    model_results["Preprocessing_Time_Seconds"] = preprocessing_time
    model_results["Peak_Process_Memory_MB"] = peak_memory

    output_file = (
        RESULTS_DIR / "prototype_performance_benchmark.csv"
    )

    model_results.to_csv(output_file, index=False)

    print("\n" + "=" * 75)
    print("BENCHMARK SUMMARY")
    print("=" * 75)

    print(
        model_results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(f"\nApproximate peak process memory: {peak_memory:.2f} MB")
    print(f"Saved benchmark: {output_file}")
    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    run_benchmark()
