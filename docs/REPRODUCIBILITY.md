# Experimental Reproducibility Guide

## 1. Overview

This document describes how to reproduce the known-category temporal
evaluation experiment for the machine-learning intrusion detection
study using the CSE-CIC-IDS2018 dataset.

All commands are executed from the project root directory.

The experiment consists of:

1. Creating capture-day training and validation datasets.
2. Preparing a reproducible training sample.
3. Fitting preprocessing transformations and selecting features.
4. Training four machine-learning classifiers.
5. Evaluating the classifiers on the temporal validation dataset.
6. Generating figures, error-analysis reports and supplementary results.

## 2. Requirements

The recorded software environment is:

- Python 3.12.3
- NumPy 2.5.5
- Pandas 3.1.1
- Scikit-learn 1.9.1
- SciPy 1.18.1
- Joblib 1.6.0
- Matplotlib 3.11.2
- Seaborn 0.13.2

Install the dependencies:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## 3. Dataset Preparation

Obtain the CSE-CIC-IDS2018 processed traffic CSV files separately.
The raw dataset is not distributed in this repository.

Place the required capture files in `data/raw/`.

The temporal experiment requires these seven files:

- Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv
- Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv
- Friday-16-02-2018_TrafficForML_CICFlowMeter.csv
- Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv
- Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv
- Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv
- Friday-23-02-2018_TrafficForML_CICFlowMeter.csv

The original feature definition must also be available at:

    models/original_features.pkl

This file is produced by the original data-preparation workflow and
is required to align the temporal experiment with the established
network-flow feature definition.

## 4. Temporal Split Creation

Run:

    python src/create_temporal_split.py

The script processes the original capture files in chunks of 50,000
records.

The temporal training dates are:

- 14 February 2018
- 15 February 2018
- 16 February 2018
- 20 February 2018
- 21 February 2018
- 22 February 2018

The validation date is:

- 23 February 2018

Expected outputs:

    data/temporal_experiment/temporal_train.csv.gz
    data/temporal_experiment/temporal_validation.csv.gz
    data/temporal_experiment/temporal_split_category_counts.csv

The category-count report records the distribution of attack
categories across the temporal splits.

## 5. Feature Preparation and Preprocessing

Run:

    python src/prepare_temporal_features.py

This stage reads the temporal training data only. It does not read
the temporal validation dataset.

The procedure includes:

1. Category-stratified reservoir sampling.
2. Median imputation.
3. Correlation-based feature selection.
4. Standard scaling.

Sampling configuration:

| Setting | Value |
|---|---:|
| Benign sample limit | 120,000 |
| Maximum per attack category | 10,000 |
| Random seed | 42 |
| Actual sample size | 202,092 |
| Original features | 78 |
| Selected features | 54 |
| Removed features | 24 |
| Correlation threshold | 0.95 |

The imputer, selected feature names and scaler are fitted using the
training sample only.

Expected preprocessing artefacts:

    models/temporal_experiment/temporal_imputer.pkl
    models/temporal_experiment/temporal_scaler.pkl
    models/temporal_experiment/temporal_original_features.pkl
    models/temporal_experiment/temporal_selected_features.pkl

Expected training and audit outputs:

    results/temporal_experiment/temporal_training_sample.npz
    results/temporal_experiment/temporal_feature_selection_audit.csv
    results/temporal_experiment/temporal_training_sample_counts.csv

## 6. Model Training

Run:

    python src/train_temporal_models.py

The prepared training sample is loaded from:

    results/temporal_experiment/temporal_training_sample.npz

Four classifiers are trained:

### Random Forest

- 100 estimators
- Maximum depth: 20
- Minimum samples per leaf: 2
- Class weighting: balanced
- Random seed: 42
- Two parallel jobs

### Linear Support Vector Machine

- C: 1.0
- Maximum iterations: 10,000
- Class weighting: balanced
- Dual setting: auto
- Random seed: 42

### Neural Network

- Hidden layers: (64, 32)
- Activation: ReLU
- Solver: Adam
- Batch size: 512
- Initial learning rate: 0.001
- Maximum iterations: 50
- Early stopping enabled
- Random seed: 42

### Histogram-Based Gradient Boosting

- Maximum iterations: 100
- Maximum leaf nodes: 31
- Learning rate: 0.1
- Early stopping enabled
- Random seed: 42

Expected model files:

    models/temporal_experiment/random_forest.pkl
    models/temporal_experiment/linear_svm.pkl
    models/temporal_experiment/neural_network.pkl
    models/temporal_experiment/gradient_boosting.pkl

Training-time report:

    results/temporal_experiment/temporal_training_times.csv

## 7. Temporal Validation

Run:

    python src/evaluate_temporal_models.py

The evaluation script loads the saved preprocessing objects and
trained classifiers. It processes the validation dataset in chunks
of 50,000 records.

The evaluation uses the estimator's default `predict()` method for
class predictions. No manually imposed classification threshold is
used in this experiment.

Continuous scores are obtained from `predict_proba()` where
available, or `decision_function()` otherwise.

The evaluation metrics are:

- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Balanced accuracy
- Matthews Correlation Coefficient
- ROC-AUC
- Average Precision

Attack-category performance is also assessed against benign traffic
from the same validation capture day.

Expected reports:

    results/temporal_experiment/temporal_validation_overall_metrics.csv
    results/temporal_experiment/temporal_validation_category_metrics.csv

The existing `PR_AUC` output column represents Average Precision
calculated using Scikit-learn's `average_precision_score`.

## 8. Figure and Error-Analysis Generation

Run:

    python src/generate_temporal_artifacts.py

This script generates validation predictions and supplementary
evaluation artefacts.

Outputs include:

- Confusion matrices for the four classifiers.
- ROC curve.
- Precision-recall curve.
- Model score distributions.
- Random Forest false-positive and false-negative analysis.
- Category-level error summaries.

Outputs are saved under:

    results/temporal_experiment/figures/
    results/temporal_experiment/error_analysis/

The generated prediction and error-analysis CSV files are also
stored in the temporal experiment results directory.

## 9. Feature Importance

Run:

    python src/generate_feature_importance.py

This analysis uses the trained Random Forest model's mean decrease
in impurity feature-importance values.

Expected outputs:

    results/temporal_experiment/random_forest_feature_importance.csv
    results/temporal_experiment/figures/random_forest_feature_importance.png

Feature importance indicates the model's relative use of features
during training. It does not establish causal relationships.

## 10. Prototype Benchmark

Run:

    python src/benchmark_prototype.py

The benchmark uses the first 100,000 records of the temporal
validation dataset.

It measures:

- Data loading time.
- Preprocessing time.
- Model loading time.
- Model inference time.
- Inference throughput.
- Saved model sizes.
- Approximate peak process memory.

The benchmark is an offline batch-inference measurement. It does
not measure live packet capture, network traffic ingestion or
end-to-end real-time deployment.

The benchmark report is saved to:

    results/temporal_experiment/prototype_performance_benchmark.csv

## 11. Experiment Configuration

The experiment configuration is recorded in:

    results/temporal_experiment/experiment_configuration.json

It documents:

- Temporal training and validation dates.
- Record counts.
- Feature selection and preprocessing settings.
- Sampling configuration.
- Model hyperparameters.
- Evaluation metrics.
- Software versions.
- Hardware specifications.

The configured random seed is 42.

## 12. Execution Order

For a complete reproduction of the temporal experiment, execute:

    python src/create_temporal_split.py
    python src/prepare_temporal_features.py
    python src/train_temporal_models.py
    python src/evaluate_temporal_models.py
    python src/generate_temporal_artifacts.py
    python src/generate_feature_importance.py
    python src/benchmark_prototype.py

Each stage depends on outputs from earlier stages. The raw dataset
and original feature definition must be available before starting.

## 13. Hardware Environment

The recorded experimental hardware is:

| Component | Specification |
|---|---|
| Processor | Intel Core i5-6300U @ 2.40 GHz |
| Physical cores | 2 |
| Logical CPUs | 4 |
| Installed memory | 7.6 GiB |
| Swap | 4.0 GiB |
| Storage capacity | 116 GiB |

Available memory and disk space vary with other running processes.
The original experiment inventory recorded approximately 3.2 GiB
available RAM and 8.4 GiB available storage.

## 14. Reproducibility and Limitations

The experiment uses fixed random seeds where configured and records
its preprocessing and model settings.

Exact numerical reproduction may still depend on software versions,
hardware, execution environment and the availability and integrity
of the original dataset files.

The temporal validation experiment evaluates attack categories
represented in its training and validation design. Results from
separate capture dates and previously unseen attack categories
require separate interpretation.

The implementation classifies previously extracted network-flow
records from CSV files. Its batch-inference benchmark should not be
interpreted as proof of live network monitoring, real-time
deployment or production readiness.
