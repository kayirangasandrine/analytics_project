"""
Reusable code for the Smart Home Occupancy Detection project.

The settings below are shared by every module (paths, feature names, valid ranges),
so they only have to be changed in one place. Import them with, for example:

    from src import FEATURES, MODEL_PATH
"""
from pathlib import Path

# Folder that contains this project (the parent of the "src" folder).
# Building paths from here makes them work from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# The only saved model: the fitted pipeline together with a description of it
MODEL_PATH = MODELS_DIR / "final_model.pkl"

# Official UCI download link and the three original files
DATA_URL = "https://archive.ics.uci.edu/static/public/357/occupancy%2Bdetection.zip"

# Each original file has one role. The final test file is only used once, at the end.
RAW_FILES = {
    "train": "datatraining.txt",   # 4-10 Feb 2015: used to train and tune the models
    "val": "datatest.txt",         # 2-4 Feb 2015: used to compare the tuned models
    "test": "datatest2.txt",       # 11-18 Feb 2015: final, untouched test set
}

# The five sensor features, in the order the model expects them
FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
TARGET = "Occupancy"

# Physically possible range for each sensor (minimum, maximum).
# Used to reject typing mistakes such as a humidity of 500 %.
VALID_RANGES = {
    "Temperature": (-10.0, 60.0),     # degrees Celsius
    "Humidity": (0.0, 100.0),         # percent
    "Light": (0.0, 5000.0),           # lux
    "CO2": (0.0, 5000.0),             # ppm
    "HumidityRatio": (0.0, 0.05),     # kg water per kg dry air
}

UNITS = {
    "Temperature": "°C",
    "Humidity": "%",
    "Light": "lux",
    "CO2": "ppm",
    "HumidityRatio": "kg/kg",
}

RANDOM_STATE = 42

# Number of time-ordered cross-validation folds inside the training week.
# With 3 or more folds, one fold falls entirely on the weekend of 7-8 Feb, which has
# no occupied minutes at all, so its F1-score is 0 for every model. 2 folds keep both
# classes in every fold (checked in the notebook).
CV_SPLITS = 2
