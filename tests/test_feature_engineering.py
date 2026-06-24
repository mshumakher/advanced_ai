from src.config import ENGINEERED_FEATURES
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer


def test_feature_engineering_adds_expected_columns():
    df = DataLoader().load_data()
    transformed = FeatureEngineer().transform(df)
    for column in ENGINEERED_FEATURES:
        assert column in transformed.columns

