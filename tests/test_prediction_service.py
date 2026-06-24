from pathlib import Path

import joblib

from src.config import BEST_MODEL_FILE
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer
from src.prediction_service import PredictionService, example_patient
from src.preprocessing import Preprocessor


def test_prediction_output_is_valid():
    if not Path(BEST_MODEL_FILE).exists():
        df = FeatureEngineer().transform(DataLoader().load_data())
        preprocessor = Preprocessor()
        X, y = preprocessor.separate_features_target(df)
        X_train, _, _, y_train, _, _ = preprocessor.split_data(X, y)
        model = ModelTrainer(preprocessor).train_models(X_train, y_train)["Logistic Regression"]
        Path(BEST_MODEL_FILE).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, BEST_MODEL_FILE)

    service = PredictionService()
    predicted_class, probability = service.predict(example_patient())
    assert predicted_class in ["Normal", "Abnormal"]
    assert probability is None or 0 <= probability <= 1

