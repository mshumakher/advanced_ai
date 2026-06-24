from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import pandas as pd
from scipy.io import arff

from src.config import ARFF_FILE, DATA_URL, RAW_DATA_DIR, ZIP_FILE, TARGET_COLUMN, ensure_directories


class DataLoader:
    """Download and load the UCI Vertebral Column binary ARFF dataset."""

    def __init__(self, data_url: str = DATA_URL, raw_dir: Path = RAW_DATA_DIR, arff_file: Path = ARFF_FILE):
        self.data_url = data_url
        self.raw_dir = raw_dir
        self.arff_file = arff_file

    def download_if_missing(self) -> None:
        ensure_directories()
        if self.arff_file.exists():
            return

        try:
            print("Dataset not found. Downloading from UCI...")
            urlretrieve(self.data_url, ZIP_FILE)
            with zipfile.ZipFile(ZIP_FILE, "r") as archive:
                archive.extractall(self.raw_dir)
            nested_file = next(self.raw_dir.rglob("column_2C_weka.arff"), None)
            if nested_file and nested_file != self.arff_file:
                shutil.copy2(nested_file, self.arff_file)
        except (URLError, OSError, zipfile.BadZipFile) as exc:
            raise RuntimeError(
                "Automatic download failed. Please download the UCI Vertebral Column dataset from "
                f"{self.data_url}, extract column_2C_weka.arff, and place it in {self.raw_dir}."
            ) from exc

        if not self.arff_file.exists():
            raise FileNotFoundError(
                f"column_2C_weka.arff was not found. Place it manually in {self.raw_dir}."
            )

    def load_data(self) -> pd.DataFrame:
        self.download_if_missing()
        raw_data, _ = arff.loadarff(self.arff_file)
        df = pd.DataFrame(raw_data)
        df.columns = [self._clean_column_name(col) for col in df.columns]

        if TARGET_COLUMN not in df.columns:
            raise ValueError(f"Expected target column '{TARGET_COLUMN}' was not found.")

        df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(self._decode_target)
        return df

    @staticmethod
    def _clean_column_name(column: str) -> str:
        return (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

    @staticmethod
    def _decode_target(value) -> str:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        mapping = {
            "normal": "Normal",
            "abnormal": "Abnormal",
            "NO": "Normal",
            "AB": "Abnormal",
        }
        return mapping.get(str(value), str(value))

