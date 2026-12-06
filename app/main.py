"""
Flask web application for the Smart Home Occupancy Detection project.

Routes
------
GET  /              Home page
GET  /predict       Prediction page (form)
POST /predict       JSON API: sensor values in, occupancy prediction out
POST /api/predict   Same JSON API (kept so both URLs work)
GET  /health        Is the app running and is the model loaded?
GET  /docs          Interactive API documentation (Swagger UI)
GET  /openapi.json  Machine-readable API description (OpenAPI 3)
"""
import json

from flask import Flask, jsonify, render_template, request

from src import config
from src.predictor import InvalidInputError, OccupancyPredictor

app = Flask(__name__)


def load_predictor():
    """Load the trained pipeline once, when the app starts. Returns None if it fails."""
    try:
        return OccupancyPredictor()
    except FileNotFoundError as error:
        print(f"[WARNING] {error}")
    except Exception as error:   # e.g. a file saved with a different scikit-learn version
        print(f"[WARNING] Could not load the model: {error}")
    return None


def load_model_info():
    """Read models/model_info.json (model name and real test scores) for the Home page."""
    try:
        with open(config.MODEL_INFO_PATH, encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


predictor = load_predictor()
model_info = load_model_info()


# ---------------------------- Pages ----------------------------

@app.route("/")
def home():
    return render_template("index.html", model_info=model_info)


@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("predict.html", model_ready=predictor is not None,
                           ranges=config.VALID_RANGES, units=config.UNITS)


# ----------------------------- API -----------------------------

@app.route("/health")
def health():
    return jsonify({"status": "healthy", "model_loaded": predictor is not None})


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict_api():
    if predictor is None:
        return jsonify({"error": "The model is not loaded on the server. Run train.py first."}), 503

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


# ------------------------ API documentation ------------------------

EXAMPLE_READING = {"Temperature": 21.6, "Humidity": 24.39, "Light": 473.0,
                   "CO2": 812.0, "HumidityRatio": 0.003888}


def build_openapi_spec():
    """Describe the API in OpenAPI 3 format. Field ranges come from src/config.py."""
    sensor_properties = {
        name: {"type": "number", "minimum": low, "maximum": high,
               "description": f"{name} in {config.UNITS[name]}"}
        for name, (low, high) in config.VALID_RANGES.items()
    }
    error_schema = {"$ref": "#/components/schemas/Error"}
    predict_operation = {
        "tags": ["Prediction"],
        "requestBody": {"required": True, "content": {"application/json": {
            "schema": {"$ref": "#/components/schemas/SensorReading"},
            "example": EXAMPLE_READING}}},
        "responses": {
            "200": {"description": "Prediction made",
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Prediction"}}}},
            "400": {"description": "Missing or invalid sensor values",
                    "content": {"application/json": {"schema": error_schema}}},
            "503": {"description": "The model is not loaded (run train.py first)",
                    "content": {"application/json": {"schema": error_schema}}},
        },
    }
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "SmartHome Energy - Occupancy Prediction API",
            "version": "1.0.0",
            "description": "Send five environmental sensor readings and get back whether the room "
                           "is predicted to be occupied, with an energy-saving recommendation.",
        },
        "paths": {
            "/health": {"get": {
                "tags": ["Status"], "summary": "Is the app running and is the model loaded?",
                "responses": {"200": {"description": "Service status", "content": {"application/json": {
                    "example": {"status": "healthy", "model_loaded": True}}}}}}},
            "/api/predict": {"post": {**predict_operation, "operationId": "predictApi",
                                      "summary": "Predict room occupancy"}},
            "/predict": {"post": {**predict_operation, "operationId": "predict",
                                  "summary": "Predict room occupancy (same as /api/predict)"}},
        },
        "components": {"schemas": {
            "SensorReading": {"type": "object", "required": config.FEATURES,
                              "properties": sensor_properties},
            "Prediction": {"type": "object", "properties": {
                "prediction": {"type": "integer", "enum": [0, 1], "description": "1 = occupied, 0 = empty"},
                "status": {"type": "string", "enum": ["Occupied", "Unoccupied"]},
                "probability_occupied": {"type": "number", "minimum": 0, "maximum": 1},
                "recommendation": {"type": "string"},
            }},
            "Error": {"type": "object", "properties": {
                "error": {"type": "string"},
                "fields": {"type": "object", "additionalProperties": {"type": "string"},
                           "description": "Error message for each invalid field"},
            }},
        }},
    }


@app.route("/openapi.json")
def openapi_spec():
    return jsonify(build_openapi_spec())


@app.route("/docs")
def api_docs():
    return render_template("docs.html")
