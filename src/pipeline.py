"""
The end-to-end pipeline: train and save the final model, then load it and make predictions.

    run_training()       download -> clean -> tune -> compare -> test once -> save
    OccupancyPredictor   loads models/final_model.pkl and predicts occupancy for new readings

models/final_model.pkl is the only saved model. It holds the fitted scikit-learn pipeline
(imputer -> scaler -> model) together with a description of it (name, parameters, scores).
"""
from datetime import datetime

import joblib
import pandas as pd
import sklearn

from src import FEATURES, MODEL_PATH, PROJECT_ROOT
from src.data_loader import DataLoader
from src.evaluation import METRIC_NAMES, ModelEvaluator
from src.models import ModelTrainer
from src.preprocessing import clean_dataset, split_features_target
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
        raise FileNotFoundError(f"Model file not found: {model_path}. Run 'python run.py train' first.")
    saved = joblib.load(model_path)
    return saved["pipeline"], saved["info"]


# --------------------------------- Training ---------------------------------

def run_training():
    """
    Reproduce the full training workflow and save models/final_model.pkl.
    The notebook runs the same steps with the same classes, so both give the same model.
    """
    # 1. Load and clean the three original files
    loader = DataLoader()
    loader.download_raw_data()

    datasets = {}
    for split in ["train", "val", "test"]:
        clean = clean_dataset(loader.load_raw(split))
        loader.save_processed(clean, split)
        datasets[split] = split_features_target(clean)
        print(f"{split:5s}: {len(clean)} rows")

    X_train, y_train = datasets["train"]
    X_val, y_val = datasets["val"]
    X_test, y_test = datasets["test"]

    # 2. Tune each model on the training data (time-based cross-validation)
    trainer = ModelTrainer()
    trainer.tune_models(X_train, y_train)
    cv_table = trainer.cv_results_table()

    # 3. Compare the tuned models on the validation set and choose one
    evaluator = ModelEvaluator()
    val_table = evaluator.compare(trainer.tuned_models, X_val, y_val)
    print("\nValidation results:")
    print(val_table.round(4).to_string(index=False))
    best_name = evaluator.select_best(val_table)
    print("\nSelected model:", best_name)

    # 4. Evaluate the chosen model once on the untouched test set
    final_model = trainer.get_best_estimator(best_name)
    test_metrics = evaluator.evaluate(final_model, X_test, y_test)
    print("Test results:", {k: round(v, 4) for k, v in test_metrics.items() if k != "Confusion matrix"})

    # 5. Save the pipeline together with a description of it
    info = build_model_info(best_name, cv_table, val_table, test_metrics)
    path = save_model(final_model, info)
    print("Saved:", path.relative_to(PROJECT_ROOT))
    return info


# -------------------------------- Prediction --------------------------------

class InvalidInputError(ValueError):
    """Raised when sensor values are missing or invalid. Keeps the per-field messages."""

    def __init__(self, errors):
        super().__init__("Some sensor values are missing or invalid.")
        self.errors = errors


class OccupancyPredictor:
    """Wraps the trained pipeline: validate input -> build a DataFrame -> predict."""

    def __init__(self, model_path=MODEL_PATH):
        # Loaded once, reused for every prediction
        self._model, self.info = load_model(model_path)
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
