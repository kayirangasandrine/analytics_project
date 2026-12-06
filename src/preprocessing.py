"""
Preprocessing functions.

clean_dataset() applies fixed rules that learn nothing from the data, so it cannot leak
information between the training, validation and test sets.

build_pipeline() creates the steps that DO learn from data (median imputer and scaler).
They sit inside a scikit-learn Pipeline, so they are fitted on training data only.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import FEATURES, TARGET, VALID_RANGES


def clean_dataset(df):
    """Return a cleaned copy of one raw dataset with the 5 features and the target."""
    clean = df.copy()

    # Keep the readings in time order (needed for time-based cross-validation)
    if "date" in clean.columns:
        clean["date"] = pd.to_datetime(clean["date"])
        clean = clean.sort_values("date")

    # The date is NOT used as a feature: the model must learn from the sensors,
    # not from this office's working hours.
    clean = clean[FEATURES + [TARGET]]

    # Physically impossible readings become missing values (the imputer fills them later)
    for name in FEATURES:
        low, high = VALID_RANGES[name]
        impossible = (clean[name] < low) | (clean[name] > high)
        clean.loc[impossible, name] = np.nan

    # A row without a label cannot be used for training or testing
    clean = clean.dropna(subset=[TARGET])
    clean[TARGET] = clean[TARGET].astype(int)

    return clean.reset_index(drop=True)


def split_features_target(df):
    """Split a cleaned dataset into X (the 5 features) and y (the target)."""
    X = df[FEATURES]
    y = df[TARGET]
    return X, y


def build_pipeline(classifier):
    """Combine missing-value filling, scaling and a classifier into one Pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # fills gaps with the training median
        ("scaler", StandardScaler()),                    # mean 0, std 1 (learned from training data)
        ("model", classifier),
    ])
