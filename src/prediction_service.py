from __future__ import annotations

import joblib
import pandas as pd

from src.config import BEST_MODEL_FILE, FEATURE_COLUMNS


class PredictionService:
    """Load the saved model and predict one patient class."""

    def __init__(self, model_path=BEST_MODEL_FILE):
        self.model_path = model_path
        self.model = joblib.load(model_path)

    def predict(self, patient_data: dict):
        row = pd.DataFrame([patient_data])
        prediction = self.model.predict(row)[0]
        class_name = "Normal" if prediction == 1 else "Abnormal"
        probability = None
        if hasattr(self.model, "predict_proba"):
            probability = float(self.model.predict_proba(row).max())
        return class_name, probability


def example_patient() -> dict:
    return {
        "pelvic_incidence": 63.0,
        "pelvic_tilt": 22.0,
        "lumbar_lordosis_angle": 39.0,
        "sacral_slope": 41.0,
        "pelvic_radius": 98.0,
        "degree_spondylolisthesis": 0.4,
        "pelvic_incidence_to_radius": 63.0 / 98.0,
        "lordosis_minus_tilt": 17.0,
        "slope_radius_interaction": 41.0 * 98.0,
    }

