from sklearn.pipeline import Pipeline

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer
from src.preprocessing import Preprocessor


def test_model_training_returns_fitted_model():
    df = FeatureEngineer().transform(DataLoader().load_data())
    preprocessor = Preprocessor()
    X, y = preprocessor.separate_features_target(df)
    X_train, _, _, y_train, _, _ = preprocessor.split_data(X, y)
    trainer = ModelTrainer(preprocessor)
    models = trainer.train_models(X_train, y_train)
    model = models["Logistic Regression"]
    assert isinstance(model, Pipeline)
    assert hasattr(model.named_steps["model"], "classes_")

