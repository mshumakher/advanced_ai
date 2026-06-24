from src.config import TARGET_COLUMN
from src.data_loader import DataLoader


def test_data_loading_returns_non_empty_dataframe():
    df = DataLoader().load_data()
    assert not df.empty


def test_target_column_exists():
    df = DataLoader().load_data()
    assert TARGET_COLUMN in df.columns

