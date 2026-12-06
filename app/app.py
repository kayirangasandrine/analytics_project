"""
SmartSolar Home - Flask web app for the Occupancy Detection project.

Routes
------
/              Home page
/predict       Prediction page (GET shows the form, POST shows a result without JavaScript)
/api/predict   JSON API used by the page's JavaScript

The trained model is the file saved by notebook/Model_training.ipynb:
    ../models/best_occupancy_model.joblib
It is a scikit-learn Pipeline that already contains the StandardScaler fitted on the
training data, so raw sensor values can be passed in directly (no separate scaler file).
"""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

# ------------------------------------------------------------------
# File locations (built from this file's folder, so the app works
# no matter which folder you start it from)
# ------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR.parent / "models"
MODEL_PATH = MODELS_DIR / "best_occupancy_model.joblib"
INFO_PATH = MODELS_DIR / "best_model_info.json"

# The five sensor features, in the same order used during training
FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]

# Allowed range for each input. These are physical limits, used to reject
# typos (e.g. humidity of 500%). Values outside the training range are
# still accepted, but the page warns that the prediction is less reliable.
VALID_RANGES = {
    "Temperature": (-10.0, 60.0),     # degrees C
    "Humidity": (0.0, 100.0),         # %
    "Light": (0.0, 5000.0),           # Lux
    "CO2": (0.0, 5000.0),             # ppm
    "HumidityRatio": (0.0, 0.05),     # kg water / kg dry air
}

# Range of each feature in the training data (from the notebook's EDA)
TRAINING_RANGES = {
    "Temperature": (19.0, 23.18),
    "Humidity": (16.745, 39.1175),
    "Light": (0.0, 1546.33),
    "CO2": (412.75, 2028.5),
    "HumidityRatio": (0.002674, 0.006476),
}

app = Flask(__name__)


# ------------------------------------------------------------------
# Load the model once, when the app starts
# ------------------------------------------------------------------
def load_model():
    """Return (model, info). model is None if the file is missing or cannot be loaded."""
    model, info = None, {}
    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
        except Exception as error:  # e.g. a different scikit-learn version
            print(f"[WARNING] Could not load the model: {error}")
    else:
        print(f"[WARNING] Model file not found: {MODEL_PATH}")
        print("          Run notebook/Model_training.ipynb to create it.")

    if INFO_PATH.exists():
        with open(INFO_PATH) as f:
            info = json.load(f)
    return model, info


model, model_info = load_model()


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------
def validate_inputs(data):
    """Check the five inputs. Returns (values, errors)."""
    values, errors = {}, {}

    for name in FEATURES:
        raw = data.get(name)
        if raw is None or str(raw).strip() == "":
            errors[name] = "This field is required."
            continue
        try:
            number = float(raw)
        except (TypeError, ValueError):
            errors[name] = "Please enter a number."
            continue
        if not math.isfinite(number):
            errors[name] = "Please enter a real number."
            continue
        low, high = VALID_RANGES[name]
        if not low <= number <= high:
            errors[name] = f"Must be between {low:g} and {high:g}."
            continue
        values[name] = number

    return values, errors


def make_prediction(values):
    """Run the model on validated values and return a result dictionary."""
    # One-row table with the columns in the training order
    input_df = pd.DataFrame([values], columns=FEATURES)

    prediction = int(model.predict(input_df)[0])

    # Probability of the predicted class, if the model supports it
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba(input_df)[0][prediction])

    # Inputs outside the range the model was trained on
    outside_range = [
        name for name in FEATURES
        if not TRAINING_RANGES[name][0] <= values[name] <= TRAINING_RANGES[name][1]
    ]

    if prediction == 1:
        label = "Occupied"
        advice = "Someone is likely in the room. Keep lighting and comfort settings active."
    else:
        label = "Unoccupied"
        advice = ("The room is likely empty. The system could switch off unnecessary lights "
                  "and reduce air-conditioning. Essential appliances such as the refrigerator stay on.")

    return {
        "prediction": prediction,
        "label": label,
        "advice": advice,
        "confidence": confidence,
        "outside_training_range": outside_range,
    }


# ------------------------------------------------------------------
# Page routes
# ------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html", model_info=model_info)


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    """Show the form. On POST (when JavaScript is off) also show the result."""
    result, errors, form_values = None, {}, {}

    if request.method == "POST":
        form_values = request.form.to_dict()
        values, errors = validate_inputs(form_values)
        if model is None:
            errors["_general"] = "The model is not available on the server."
        elif not errors:
            result = make_prediction(values)

    return render_template("predict.html", result=result, errors=errors,
                           form_values=form_values, model_ready=model is not None)


# ------------------------------------------------------------------
# API route (used by static/js/main.js)
# ------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    if model is None:
        return jsonify({"error": "The model is not available on the server. "
                                 "Run the training notebook to create it."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Please send the sensor values as JSON."}), 400

    values, errors = validate_inputs(data)
    if errors:
        return jsonify({"error": "Some values are missing or invalid.", "fields": errors}), 400

    try:
        return jsonify(make_prediction(values))
    except Exception as error:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed on the server: {error}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=8000)
