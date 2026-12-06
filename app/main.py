"""
Flask web application for the Smart Home Occupancy Detection project.

Routes
------
GET  /              Home page
GET  /predict       Prediction page (form)
POST /predict       JSON API: sensor values in, occupancy prediction out
POST /api/predict   Same JSON API (kept so both URLs work)
GET  /health        Is the app running and is the model loaded?
"""
from flask import Flask, jsonify, render_template, request

from src import UNITS, VALID_RANGES
from src.pipeline import InvalidInputError, OccupancyPredictor

app = Flask(__name__)


def load_predictor():
    """Load models/final_model.pkl once, when the app starts. Returns None if it fails."""
    try:
        return OccupancyPredictor()
    except FileNotFoundError as error:
        print(f"[WARNING] {error}")
    except Exception as error:   # e.g. a file saved with a different scikit-learn version
        print(f"[WARNING] Could not load the model: {error}")
    return None


predictor = load_predictor()
# Model name and real test scores for the Home page (saved inside final_model.pkl)
model_info = predictor.info if predictor else {}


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
@app.route("/api/predict", methods=["POST"])
def predict_api():
    if predictor is None:
        return jsonify({"error": "The model is not loaded on the server. Run 'python run.py train' first."}), 503

    data = request.get_json(silent=True)    # None if the body is not valid JSON
    if not isinstance(data, dict):
        return jsonify({"error": "Please send the five sensor values as a JSON object."}), 400

    try:
        result = predictor.predict(data)
    except InvalidInputError as error:
        return jsonify({"error": str(error), "fields": error.errors}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed on the server."}), 500

    return jsonify(result)
