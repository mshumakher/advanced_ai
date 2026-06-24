from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.preprocessing import Preprocessor


def test_train_validation_test_split_preserves_row_count():
    df = FeatureEngineer().transform(DataLoader().load_data())
    preprocessor = Preprocessor()
    X, y = preprocessor.separate_features_target(df)
    X_train, X_validation, X_test, y_train, y_validation, y_test = preprocessor.split_data(X, y)
    assert len(X_train) + len(X_validation) + len(X_test) == len(df)
    assert len(y_train) + len(y_validation) + len(y_test) == len(df)

