from __future__ import annotations

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import RANDOM_STATE, TARGET_COLUMN


class Preprocessor:
    """Prepare features, encode target labels, and create reproducible splits."""

    def __init__(self):
        self.label_encoder = LabelEncoder()

    def separate_features_target(self, df: pd.DataFrame):
        X = df.drop(columns=[TARGET_COLUMN])
        y = self.label_encoder.fit_transform(df[TARGET_COLUMN])
        return X, y

    def build_numeric_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

    def split_data(self, X, y):
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        X_validation, X_test, y_validation, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=0.50,
            random_state=RANDOM_STATE,
            stratify=y_temp,
        )
        return X_train, X_validation, X_test, y_train, y_validation, y_test

