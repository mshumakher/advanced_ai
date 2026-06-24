# Vertebral Column Abnormality Classification

Student name: Maksym Shumakher  
Course: Advanced Artificial Intelligence

## Project Goal

This project builds a simple machine learning program that predicts whether a patient has a vertebral column abnormality based on biomechanical measurements.

The project is intentionally beginner-friendly and suitable for a university presentation. It includes data loading, exploratory data analysis, feature engineering, preprocessing, model training, hyperparameter tuning, evaluation, prediction, and unit tests.

## Dataset

Dataset: UCI Machine Learning Repository, Vertebral Column Data Set  
Source: https://archive.ics.uci.edu/ml/machine-learning-databases/00212/vertebral_column_data.zip  
File used: `column_2C_weka.arff`

The binary classification version contains two target classes:

- Normal
- Abnormal

## Features

- pelvic_incidence
- pelvic_tilt
- lumbar_lordosis_angle
- sacral_slope
- pelvic_radius
- degree_spondylolisthesis

Target variable:

- class

## Feature Engineering

The project adds three engineered features:

- pelvic_incidence_to_radius = pelvic_incidence / pelvic_radius
- lordosis_minus_tilt = lumbar_lordosis_angle - pelvic_tilt
- slope_radius_interaction = sacral_slope * pelvic_radius

Division by zero is handled safely.

## Models Used

Baseline:

- DummyClassifier

Main classifiers:

- Logistic Regression
- Random Forest
- Support Vector Machine
- Gradient Boosting

Hyperparameter tuning is performed with GridSearchCV for:

- Logistic Regression
- Random Forest
- SVM

## Train / Validation / Test Split

The project uses a stratified split with `random_state=42`:

- 70% train
- 15% validation
- 15% test

Validation data is used to compare models. The final best model is evaluated on the test set.

## Installation

Open PowerShell in the project folder:

```powershell
cd "C:\Users\makss\Documents\New project\advanced_ai_vertebral_column_project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## How to Run the Full Project

```powershell
python main.py
```

This command will:

- download/load the dataset;
- run EDA;
- create engineered features;
- split the dataset;
- train baseline and machine learning models;
- tune selected models;
- evaluate all models;
- save reports, plots, and the best model.

## How to Make a Prediction

Run this after `python main.py`, because the best model must be saved first:

```powershell
python predict.py
```

The script prints:

- predicted class;
- predicted probability if available.

## How to Run Tests

```powershell
python -m pytest
```

## Expected Outputs

Reports:

- `outputs/reports/descriptive_statistics.csv`
- `outputs/reports/class_distribution.csv`
- `outputs/reports/correlation_matrix.csv`
- `outputs/reports/model_comparison.csv`
- `outputs/reports/best_model_metrics.json`
- `outputs/reports/classification_report.txt`

Figures:

- `outputs/figures/class_distribution.png`
- `outputs/figures/correlation_heatmap.png`
- `outputs/figures/feature_histograms.png`
- `outputs/figures/boxplots_by_class.png`
- `outputs/figures/confusion_matrix_best_model.png`
- `outputs/figures/roc_curve_best_model.png`

Model:

- `outputs/models/best_model.joblib`

Processed data:

- `data/processed/vertebral_column_processed.csv`

## Project Structure

```text
advanced_ai_vertebral_column_project/
data/
  raw/
  processed/
notebooks/
  eda.ipynb
outputs/
  figures/
  models/
  reports/
src/
  __init__.py
  config.py
  data_loader.py
  preprocessing.py
  feature_engineering.py
  eda.py
  model_training.py
  evaluation.py
  prediction_service.py
  pipeline.py
tests/
  test_data_loader.py
  test_preprocessing.py
  test_feature_engineering.py
  test_model_training.py
  test_prediction_service.py
scripts/
  download_data.py
main.py
predict.py
requirements.txt
README.md
project_report.md
presentation_outline.md
.gitignore
```

## Grading Criteria Checklist

- Working program: `python main.py`
- OOP / classes: DataLoader, EDAAnalyzer, FeatureEngineer, Preprocessor, ModelTrainer, Evaluator, PredictionService
- GitHub-ready structure: organized folders, README, requirements, .gitignore
- Preliminary data analysis: descriptive statistics, class distribution, correlation matrix, EDA plots
- Feature engineering: three engineered features
- Train / validation / test split: stratified 70/15/15 split
- Model training: five models including baseline
- Alternative classifiers and hyperparameter tuning: GridSearchCV for Logistic Regression, Random Forest, SVM
- Unit testing: pytest tests in `tests/`
- Evaluation metrics: accuracy, precision, recall, F1, ROC AUC, confusion matrix

## What to Commit to GitHub

Commit:

- `src/`
- `tests/`
- `scripts/`
- `notebooks/eda.ipynb`
- `main.py`
- `predict.py`
- `requirements.txt`
- `README.md`
- `project_report.md`
- `presentation_outline.md`
- `.gitignore`

Do not commit generated or downloaded files:

- `.venv/`
- `__pycache__/`
- `.pytest_cache/`
- `data/raw/*.zip`
- `data/raw/*.arff`
- `data/processed/*.csv`
- `outputs/figures/*.png`
- `outputs/models/*.joblib`
- `outputs/reports/*.csv`
- `outputs/reports/*.json`
- `outputs/reports/*.txt`

