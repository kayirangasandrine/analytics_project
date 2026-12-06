"""
Saving, loading and using the final model.

    build_model_info()   describes the chosen model (name, parameters, real scores)
    save_model()         writes a model file in the same format the notebook uses
    load_model()         reads it back
    OccupancyPredictor   validates new readings and predicts occupancy with the loaded model

models/final_model.pkl is the only saved model. It holds the fitted scikit-learn pipeline
(imputer -> scaler -> model) together with a description of it (name, parameters, scores).
It is created by notebooks/exploratory_analysis.ipynb and loaded by app/main.py.
"""
from datetime import datetime

import joblib
import pandas as pd
import sklearn

from src import FEATURES, MODEL_PATH
from src.evaluation import METRIC_NAMES
from src.validator import DataValidator

STATUS = {1: "Occupied", 0: "Unoccupied"}

RECOMMENDATIONS = {
    1: "The room appears to be occupied. Normal comfort and lighting settings may be maintained.",
    0: "The room appears to be empty. Consider switching off unnecessary lighting and adjusting AC settings.",
}


# ----------------------------- Saving and loading -----------------------------

def build_model_info(best_name, cv_table, validation_table, test_metrics):
    """Collect the facts about the chosen model that are saved with it."""
    cv_row = cv_table[cv_table["Model"] == best_name].iloc[0]
    val_row = validation_table[validation_table["Model"] == best_name].iloc[0]
    return {
        "model_name": best_name,
        "best_parameters": {key: str(value) for key, value in cv_row["Best parameters"].items()},
        "features": FEATURES,
        "labels": {"0": "Unoccupied", "1": "Occupied"},
        "cv_f1_mean": round(float(cv_row["CV f1"]), 4),
        "validation_metrics": {m: round(float(val_row[m]), 4) for m in METRIC_NAMES},
        "test_metrics": {m: round(float(test_metrics[m]), 4) for m in METRIC_NAMES},
        "test_confusion_matrix": test_metrics["Confusion matrix"],
        "scikit_learn_version": sklearn.__version__,
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def save_model(model, info, model_path=MODEL_PATH):
    """Save the fitted pipeline and its description together in one file."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "info": info}, model_path)
    return model_path


def load_model(model_path=MODEL_PATH):
    """Return (pipeline, info) from a file written by save_model()."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}. Run notebooks/exploratory_analysis.ipynb first.")
    saved = joblib.load(model_path)
    return saved["pipeline"], saved["info"]


# -------------------------------- Prediction --------------------------------

class InvalidInputError(ValueError):
    """Raised when sensor values are missing or invalid. Keeps the per-field messages."""

    def __init__(self, errors):
        super().__init__("Some sensor values are missing or invalid.")
        self.errors = errors


class OccupancyPredictor:
    """
    Wraps the trained pipeline: validate input -> build a DataFrame -> predict.

    Give it a model that is already loaded (this is what app/main.py does):
        OccupancyPredictor(model=pipeline, info=info)
    or let it load the saved file itself (used by the tests):
        OccupancyPredictor()
    """

    def __init__(self, model_path=MODEL_PATH, model=None, info=None):
        if model is None:
            model, info = load_model(model_path)
        self._model = model                        # loaded once, reused for every prediction
        self.info = info or {}
        self._validator = DataValidator()          # composition: the predictor HAS a validator

    def predict(self, sensor_values):
        """
        Predict occupancy for one reading, e.g.
        {"Temperature": 23.5, "Humidity": 45.0, "Light": 350.0, "CO2": 650.0, "HumidityRatio": 0.004}
        """
        values, errors = self._validator.validate_input(sensor_values)
        if errors:
            raise InvalidInputError(errors)

        # One-row table with the columns in the same order used for training
        input_df = pd.DataFrame([values], columns=FEATURES)
        prediction = int(self._model.predict(input_df)[0])

        result = {
            "prediction": prediction,
            "status": STATUS[prediction],
            "recommendation": RECOMMENDATIONS[prediction],
        }

        # Some models (e.g. SVM without probability=True) cannot give probabilities
        if hasattr(self._model, "predict_proba"):
            probability = self._model.predict_proba(input_df)[0][1]
            result["probability_occupied"] = round(float(probability), 4)

        return result

    def predict_table(self, table):
        """
        Predict occupancy for every row of a table (one row per house/room), e.g. an uploaded CSV.

        The table must contain the five feature columns; any other columns (such as a house ID)
        are kept. Returns a copy of the table with four columns added:
        Prediction (1/0), Status, Probability occupied and Recommendation, plus Error, which explains
        why a row could not be predicted. A bad row never stops the other rows from being predicted.
        """
        results = table.copy()
        valid_rows = {}          # row position -> checked values
        errors = [""] * len(table)

        for position, row in enumerate(table[FEATURES].to_dict(orient="records")):
            values, row_errors = self._validator.validate_input(row)
            if row_errors:
                errors[position] = "; ".join(f"{name}: {message}" for name, message in row_errors.items())
            else:
                valid_rows[position] = values

        predictions = [None] * len(table)
        probabilities = [None] * len(table)
        if valid_rows:
            # All valid rows go through the loaded model in ONE call (fast, even for thousands of rows)
            input_df = pd.DataFrame(list(valid_rows.values()), columns=FEATURES)
            predicted = self._model.predict(input_df)
            proba = (self._model.predict_proba(input_df)[:, 1]
                     if hasattr(self._model, "predict_proba") else [None] * len(input_df))
            for position, label, probability in zip(valid_rows, predicted, proba):
                predictions[position] = int(label)
                probabilities[position] = None if probability is None else round(float(probability), 4)

        results["Prediction"] = pd.array(predictions, dtype="Int64")      # Int64 allows empty cells
        results["Status"] = [STATUS.get(p, "") if p is not None else "" for p in predictions]
        results["Probability occupied"] = probabilities
        results["Recommendation"] = [RECOMMENDATIONS.get(p, "") if p is not None else "" for p in predictions]
        results["Error"] = errors
        return results
