# Presentation Outline

## Slide 1: Project Goal

- Topic: Vertebral Column Abnormality Classification
- Student: Maksym Shumakher
- Goal: predict Normal vs Abnormal patients from biomechanical features

## Slide 2: Dataset

- UCI Vertebral Column Data Set
- Binary classification version
- 6 biomechanical features
- Target classes: Normal and Abnormal

## Slide 3: EDA

- Descriptive statistics
- Class distribution
- Correlation matrix
- Histograms and boxplots

## Slide 4: Feature Engineering

- pelvic_incidence_to_radius
- lordosis_minus_tilt
- slope_radius_interaction
- Why simple engineered features can help

## Slide 5: Models

- DummyClassifier baseline
- Logistic Regression
- Random Forest
- SVM
- Gradient Boosting

## Slide 6: Hyperparameter Tuning and Evaluation

- GridSearchCV for Logistic Regression, Random Forest, SVM
- Metrics: accuracy, precision, recall, F1, ROC AUC
- Confusion matrix for best model

## Slide 7: Results and Best Model

- Show `model_comparison.csv`
- Explain which model achieved the best validation F1 score
- Discuss test set performance

## Slide 8: Conclusion

- The project builds a full ML pipeline
- The model can support classification, but not replace medical diagnosis
- Possible future work: more data, clinical features, external validation

