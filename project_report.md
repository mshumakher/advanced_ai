# Vertebral Column Abnormality Classification - Project Report

Student name: Maksym Shumakher  
Course: Advanced Artificial Intelligence

## Introduction

The goal of this project is to classify patients as Normal or Abnormal based on biomechanical measurements of the vertebral column. This is a binary classification problem and is suitable for demonstrating a complete machine learning workflow.

## Dataset

The dataset comes from the UCI Machine Learning Repository: Vertebral Column Data Set. The project uses the binary file `column_2C_weka.arff`, which contains six biomechanical features and one target variable.

Features:

- pelvic_incidence
- pelvic_tilt
- lumbar_lordosis_angle
- sacral_slope
- pelvic_radius
- degree_spondylolisthesis

Target:

- class: Normal or Abnormal

## Problem Formulation

The task is supervised binary classification. The model receives biomechanical feature values for a patient and predicts whether the patient belongs to the Normal or Abnormal class.

## Preliminary Data Analysis

The EDA step generates:

- descriptive statistics;
- class distribution;
- correlation matrix;
- class distribution plot;
- correlation heatmap;
- feature histograms;
- boxplots by class.

These outputs help understand feature ranges, class balance, and relationships between biomechanical measurements.

## Feature Engineering

Three extra features are created:

- `pelvic_incidence_to_radius`
- `lordosis_minus_tilt`
- `slope_radius_interaction`

These features are simple combinations of existing measurements and are easy to explain in a presentation.

## Train / Validation / Test Split

The project uses a reproducible stratified split with `random_state=42`:

- 70% training data;
- 15% validation data;
- 15% test data.

Stratification keeps the Normal/Abnormal class proportion similar in all subsets.

## Models

The project trains one baseline and four machine learning classifiers:

- DummyClassifier
- Logistic Regression
- Random Forest
- Support Vector Machine
- Gradient Boosting

The baseline shows the minimum performance expected from a simple majority-class model.

## Hyperparameter Tuning

GridSearchCV is used for:

- Logistic Regression
- Random Forest
- SVM

The scoring metric for tuning is F1 score, because it balances precision and recall.

## Results

After running `python main.py`, model results are saved in:

- `outputs/reports/model_comparison.csv`
- `outputs/reports/best_model_metrics.json`
- `outputs/reports/classification_report.txt`

The comparison table includes:

- accuracy
- precision
- recall
- F1 score
- ROC AUC when available

Final test set results for the selected model:

| Metric | Value |
|---|---:|
| Accuracy | 0.8298 |
| Precision | 0.7333 |
| Recall | 0.7333 |
| F1 score | 0.7333 |
| ROC AUC | 0.9292 |

## Best Model

The best model was Gradient Boosting. It was selected based on validation performance and then evaluated on the independent test set.

The final model is saved as:

`outputs/models/best_model.joblib`

The project also saves:

- best model confusion matrix;
- ROC curve if available.

## Limitations

The dataset is relatively small, so model performance may vary depending on the split. The features are useful biomechanical measurements, but a real medical diagnosis would require additional clinical information and expert review.

## Conclusion

This project demonstrates a complete and understandable machine learning pipeline for vertebral column abnormality classification. It covers data loading, EDA, feature engineering, preprocessing, model training, hyperparameter tuning, evaluation, prediction, and unit testing.

The final ROC AUC of 0.9292 means that the Gradient Boosting model separates Normal and Abnormal cases well. The F1 score of 0.7333 means that the balance between precision and recall is acceptable, but not perfect. This project should be treated as a machine learning demonstration and should not be used as a real medical diagnosis tool.
