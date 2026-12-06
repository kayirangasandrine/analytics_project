"""
Flask web application for the Smart Home Occupancy Detection project.

The saved model (models/final_model.pkl) is loaded ONCE when the app starts.
Every prediction is made by that saved pipeline; the app never trains anything.

Routes
------
GET  /          Home page
GET  /predict   Prediction page (form)
POST /predict   JSON API: the five sensor values in, the occupancy prediction out
GET  /health    Is the app running and is the model loaded?
"""
import joblib
from flask import Flask, jsonify, render_template, request

from src import MODEL_PATH, UNITS, VALID_RANGES
from src.pipeline import InvalidInputError, OccupancyPredictor

app = Flask(__name__)


# ------------------------ Load the saved model ------------------------
# This runs ONCE, when the app starts. MODEL_PATH is models/final_model.pkl.
# The file is written at the end of notebooks/exploratory_analysis.ipynb and holds two things:
#   "pipeline" - the fitted scikit-learn pipeline (imputer -> scaler -> Logistic Regression)
#   "info"     - its name, best parameters and real test scores

def load_saved_model():
    """Load models/final_model.pkl. Returns (pipeline, info), or (None, {}) if it cannot be loaded."""
    if not MODEL_PATH.exists():
        print(f"[WARNING] Model file not found: {MODEL_PATH}. Run notebooks/exploratory_analysis.ipynb first.")
        return None, {}
    try:
        saved = joblib.load(MODEL_PATH)
        return saved["pipeline"], saved["info"]
    except Exception as error:   # e.g. a file saved with a different scikit-learn version
        print(f"[WARNING] Could not load the model: {error}")
        return None, {}


model, model_info = load_saved_model()
print(f"Loaded model: {model_info.get('model_name', 'none')} from {MODEL_PATH}")

# The predictor uses the loaded model for every request (it validates the input, then calls model.predict)
predictor = OccupancyPredictor(model=model, info=model_info) if model is not None else None


def error_response(message, status, **extra):
    """Every API error has the same shape: {"error": "...", ...}."""
    return jsonify({"error": message, **extra}), status


def model_not_loaded():
    return error_response("The model is not loaded on the server. Run notebooks/exploratory_analysis.ipynb first.", 503)


# ---------------------------- Pages ----------------------------

@app.route("/")
def home():
    return render_template("index.html", model_info=model_info)


@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("predict.html", model_ready=predictor is not None,
                           ranges=VALID_RANGES, units=UNITS)


# ----------------------------- API -----------------------------

@app.route("/health")
def health():
    return jsonify({"status": "healthy", "model_loaded": predictor is not None})


@app.route("/predict", methods=["POST"])
def predict_api():
    """Predict occupancy for one reading sent as a JSON object, using the loaded model."""
    if predictor is None:
        return model_not_loaded()

    data = request.get_json(silent=True)    # None if the body is not valid JSON
    if not isinstance(data, dict):
        return error_response("Please send the five sensor values as a JSON object.", 400)

    try:
        result = predictor.predict(data)
    except InvalidInputError as error:
        return error_response(str(error), 400, fields=error.errors)
    except Exception:
        app.logger.exception("Prediction failed")
        return error_response("Prediction failed on the server.", 500)

    return jsonify(result)
