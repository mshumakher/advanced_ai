from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import RANDOM_STATE


class ModelTrainer:
    """Train baseline and alternative classifiers with simple hyperparameter tuning."""

    def __init__(self, preprocessor):
        self.preprocessor = preprocessor

    def _pipeline(self, estimator) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessing", self.preprocessor.build_numeric_pipeline()),
                ("model", estimator),
            ]
        )

    def get_models(self):
        return {
            "DummyClassifier": self._pipeline(DummyClassifier(strategy="most_frequent")),
            "Logistic Regression": self._pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            "Random Forest": self._pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
            "SVM": self._pipeline(SVC(random_state=RANDOM_STATE)),
            "Gradient Boosting": self._pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE)),
        }

    def train_models(self, X_train, y_train):
        trained = {}
        for name, model in self.get_models().items():
            model.fit(X_train, y_train)
            trained[name] = model
        return trained

    def tune_models(self, X_train, y_train):
        grids = {
            "Logistic Regression": (
                self._pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                {"model__C": [0.1, 1.0, 10.0]},
            ),
            "Random Forest": (
                self._pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
                {"model__n_estimators": [100, 200], "model__max_depth": [None, 3, 5]},
            ),
            "SVM": (
                self._pipeline(SVC(random_state=RANDOM_STATE)),
                {"model__C": [0.1, 1.0, 10.0], "model__kernel": ["linear", "rbf"]},
            ),
        }

        tuned = {}
        for name, (model, params) in grids.items():
            search = GridSearchCV(model, params, cv=5, scoring="f1", n_jobs=-1)
            search.fit(X_train, y_train)
            tuned[f"{name} Tuned"] = search.best_estimator_
            print(f"{name} best params: {search.best_params_}")
        return tuned
