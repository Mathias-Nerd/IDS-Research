# Intrusion Detection System Using Machine Learning

## 1. Project Overview

This project investigates the application of machine-learning algorithms
to network intrusion detection using the CSE-CIC-IDS2018 dataset.

The study examines the ability of selected machine-learning models to
distinguish benign network traffic from malicious traffic using
network-flow features.

The implementation uses Python and Scikit-learn. It includes data
quality assessment, preprocessing, feature selection, model training,
temporal evaluation, performance analysis and prototype benchmarking.

The current implementation operates on previously collected CSV
network-flow records. It is an offline classification experiment and
does not perform live packet capture or real-time network monitoring.

## 2. Dataset

The study uses the CSE-CIC-IDS2018 dataset.

The original dataset contains network-flow records collected across
multiple capture dates and includes benign traffic and different
categories of attacks.

The raw dataset is not included in this repository because of its
large storage requirements.

The original dataset files should be obtained separately from the
official CSE-CIC-IDS2018 dataset source and placed in:

    data/raw/

## 3. Experimental Design

The project includes a known-category temporal evaluation.

### Temporal training and validation

| Dataset | Capture dates | Records |
|---|---|---:|
| Training | 14, 15, 16, 20, 21 and 22 February 2018 | 13,191,622 |
| Validation | 23 February 2018 | 1,048,575 |

The temporal experiment uses a category-stratified reservoir sample
of the training data for model development.

The resulting training sample contains 202,092 records.

Sampling configuration:

- Benign traffic limit: 120,000 records.
- Attack-category limit: 10,000 records per category.
- Random seed: 42.

## 4. Data Preprocessing

The temporal experiment begins with 78 network-flow features.

Feature selection retains 54 features and removes 24.

The preprocessing procedure includes:

1. Median imputation.
2. Correlation-based feature filtering using a threshold of 0.95.
3. Feature scaling using StandardScaler.

Preprocessing parameters are fitted using the temporal training
sample only and then applied to the validation data.

## 5. Machine-Learning Models

Four machine-learning classifiers are evaluated:

- Random Forest
- Linear Support Vector Machine
- Neural Network (MLPClassifier)
- Histogram-Based Gradient Boosting

The model configurations and random seeds are recorded in:

    results/temporal_experiment/experiment_configuration.json

## 6. Evaluation Metrics

The evaluation considers:

- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Balanced accuracy
- Matthews Correlation Coefficient (MCC)
- ROC-AUC
- Average Precision

The study also examines attack-category performance, classification
errors, score distributions, ROC curves, precision-recall curves and
Random Forest feature importance.

Average Precision is the calculation used for the precision-recall
summary metric. Some existing result files label this column PR_AUC.

## 7. Project Structure

    IDS-Research/
    ├── data/
    │   ├── raw/
    │   ├── samples/
    │   ├── splits/
    │   └── temporal_experiment/
    ├── docs/
    ├── models/
    │   └── temporal_experiment/
    ├── notebooks/
    ├── results/
    │   └── temporal_experiment/
    ├── src/
    ├── requirements.txt
    └── README.md

### Main source-code areas

The `src/` directory contains scripts for:

- Dataset inspection and auditing.
- Data cleaning and preparation.
- Training and validation split creation.
- Feature preparation and selection.
- Model training and evaluation.
- Temporal evaluation and attack-category analysis.
- Threshold analysis and feature-importance generation.
- Prototype inference benchmarking.

## 8. Software and Hardware Environment

The recorded experimental environment is:

| Component | Version or specification |
|---|---|
| Python | 3.12.3 |
| NumPy | 2.5.5 |
| Pandas | 3.1.1 |
| Scikit-learn | 1.9.1 |
| SciPy | 1.18.1 |
| Joblib | 1.6.0 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| Processor | Intel Core i5-6300U @ 2.40 GHz |
| Physical cores | 2 |
| Logical CPUs | 4 |
| Installed RAM | 7.6 GiB |

## 9. Installation

Create and activate a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the pinned dependencies:

    python -m pip install -r requirements.txt

The raw dataset must be obtained separately before running the
data-processing and training workflows.

## 10. Reproducibility

The temporal experiment configuration is recorded in:

    results/temporal_experiment/experiment_configuration.json

This file documents the temporal dates, record counts, sampling
procedure, preprocessing settings, model hyperparameters, evaluation
metrics, software versions and hardware specifications.

The experiments use random seed 42 where configured.

## 11. Scope and Limitations

The current implementation evaluates machine-learning classifiers
using offline network-flow CSV data.

The temporal validation experiment evaluates attack categories
represented in its training and validation design. Separate test
categories and capture dates require careful interpretation because
attack category and capture date may be confounded.

The prototype benchmark measures batch inference performance on
previously extracted network-flow records. It should not be interpreted
as evidence of live packet inspection, real-time network deployment
or production readiness.

The results should therefore be understood within the limits of the
dataset, experimental design and computing environment.
