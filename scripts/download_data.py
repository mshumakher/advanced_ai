import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_loader import DataLoader


if __name__ == "__main__":
    DataLoader().download_if_missing()
    print("Dataset is available in data/raw/.")
