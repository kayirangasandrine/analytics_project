"""
DataLoader: downloads, reads and saves the Occupancy Detection data files.
"""
import shutil
import urllib.request
import zipfile

import pandas as pd

from src import DATA_URL, PROCESSED_DIR, RAW_DIR, RAW_FILES


class DataLoader:
    """Reads the raw UCI files and the processed CSV files."""

    def __init__(self, raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir

    def raw_files_exist(self):
        """Return True if all three original files are in the raw folder."""
        for file_name in RAW_FILES.values():
            if not (self.raw_dir / file_name).exists():
                return False
        return True

    def download_raw_data(self):
        """Download the dataset from UCI, unless the files are already saved."""
        if self.raw_files_exist():
            print("Raw files already exist - skipping the download.")
            return

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        zip_path = self.raw_dir / "occupancy_detection.zip"
        extract_dir = self.raw_dir / "extracted"

        try:
            print("Downloading the dataset from UCI...")
            urllib.request.urlretrieve(DATA_URL, zip_path)
        except OSError as error:
            raise ConnectionError(f"Could not download the dataset: {error}")

        with zipfile.ZipFile(zip_path) as zip_file:
            zip_file.extractall(extract_dir)

        # The UCI zip sometimes contains another zip inside it
        for inner_zip in extract_dir.rglob("*.zip"):
            with zipfile.ZipFile(inner_zip) as zip_file:
                zip_file.extractall(inner_zip.parent)

        # Copy the three text files into data/raw, then remove the temporary files
        for file_name in RAW_FILES.values():
            found = list(extract_dir.rglob(file_name))
            if not found:
                raise FileNotFoundError(f"{file_name} was not found inside the downloaded zip.")
            shutil.copy(found[0], self.raw_dir / file_name)

        shutil.rmtree(extract_dir)
        zip_path.unlink()
        print("Download complete.")

    def load_raw(self, split):
        """Load one original file. split is 'train', 'val' or 'test'."""
        if split not in RAW_FILES:
            raise ValueError(f"split must be one of {list(RAW_FILES)}, not '{split}'.")

        path = self.raw_dir / RAW_FILES[split]
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Call download_raw_data() first.")

        # The first column of each file is a record number, so pandas uses it as the index
        return pd.read_csv(path)

    def save_processed(self, df, split):
        """Save a cleaned dataset as data/processed/<split>_processed.csv."""
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        path = self.processed_dir / f"{split}_processed.csv"
        df.to_csv(path, index=False)
        return path

    def load_processed(self, split):
        """Load a cleaned dataset saved by save_processed()."""
        path = self.processed_dir / f"{split}_processed.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run the notebook or 'python run.py train' first.")
        return pd.read_csv(path)
