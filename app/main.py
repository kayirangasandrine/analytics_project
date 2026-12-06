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

Batch prediction (many houses at once)
--------------------------------------
GET  /batch            Upload page
POST /batch            Upload a CSV or Excel file -> a prediction for every row, shown in a table
GET  /batch/template   Download a CSV template: 10 example houses with the five required columns
"""
import base64
import io
import re

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from src import FEATURES, MODEL_PATH, UNITS, VALID_RANGES
from src.pipeline import InvalidInputError, OccupancyPredictor

MAX_UPLOAD_MB = 5             # larger files are rejected before they are read
MAX_BATCH_ROWS = 10_000       # rows per uploaded file
MAX_ROWS_SHOWN = 200          # rows shown on the page (the download always has every row)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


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


# ------------------------- Batch prediction -------------------------
# Upload a CSV or Excel file with one row per house/room and the five sensor columns.
# Every row is checked and predicted with the loaded model; the file is never saved on the server.

class UploadError(ValueError):
    """A problem with the uploaded file itself (wrong type, unreadable, missing columns...)."""


def simplify(name):
    """'Humidity Ratio', 'humidity_ratio' and 'HumidityRatio' all become 'humidityratio'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def read_uploaded_table(uploaded_file):
    """Read an uploaded .csv/.xlsx file into a DataFrame whose feature columns use the model's names."""
    filename = (uploaded_file.filename or "").lower()
    if filename.endswith(".csv"):
        reader = pd.read_csv
    elif filename.endswith(".xlsx"):
        reader = pd.read_excel
    else:
        raise UploadError("Please upload a .csv or .xlsx (Excel) file.")

    try:
        table = reader(io.BytesIO(uploaded_file.read()))
    except Exception:
        raise UploadError("The file could not be read. Check that it is a valid CSV or Excel file.")

    # Match the column names loosely, so "humidity ratio" or "co2" are accepted too
    wanted = {simplify(feature): feature for feature in FEATURES}
    table = table.rename(columns={col: wanted[simplify(col)] for col in table.columns if simplify(col) in wanted})

    missing = [feature for feature in FEATURES if feature not in table.columns]
    if missing:
        raise UploadError(f"Missing column(s): {', '.join(missing)}. "
                          f"The file needs these columns: {', '.join(FEATURES)}.")
    table = table.dropna(how="all")          # ignore completely empty rows (common at the end of Excel sheets)
    if table.empty:
        raise UploadError("The file has no data rows.")
    if len(table) > MAX_BATCH_ROWS:
        raise UploadError(f"The file has {len(table):,} rows. Please upload at most {MAX_BATCH_ROWS:,} rows.")
    return table.reset_index(drop=True)


def batch_page(**context):
    return render_template("batch.html", model_ready=predictor is not None, features=FEATURES,
                           units=UNITS, ranges=VALID_RANGES, max_rows=MAX_BATCH_ROWS,
                           max_mb=MAX_UPLOAD_MB, **context)


@app.route("/batch", methods=["GET"])
def batch_upload_page():
    return batch_page()


@app.route("/batch", methods=["POST"])
def batch_predict():
    if predictor is None:
        return batch_page(error="The model is not loaded. Run notebooks/exploratory_analysis.ipynb first."), 503

    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        return batch_page(error="Please choose a CSV or Excel file to upload."), 400

    try:
        table = read_uploaded_table(uploaded_file)
        results = predictor.predict_table(table)
    except UploadError as error:
        return batch_page(error=str(error)), 400
    except Exception:
        app.logger.exception("Batch prediction failed")
        return batch_page(error="Prediction failed on the server."), 500

    predicted = results["Status"] != ""
    summary = {
        "rows": len(results),
        "predicted": int(predicted.sum()),
        "occupied": int((results["Status"] == "Occupied").sum()),
        "unoccupied": int((results["Status"] == "Unoccupied").sum()),
        "errors": int((~predicted).sum()),
    }

    # The full results as a CSV file the browser can download directly (nothing is stored on the server)
    csv_text = results.to_csv(index=False)
    download_href = "data:text/csv;base64," + base64.b64encode(csv_text.encode("utf-8")).decode("ascii")
    download_name = re.sub(r"\.(csv|xlsx)$", "", uploaded_file.filename, flags=re.I) + "_predictions.csv"

    return batch_page(
        summary=summary,
        columns=list(results.columns),
        rows=results.head(MAX_ROWS_SHOWN).astype(object).fillna("").to_dict(orient="records"),
        rows_shown=min(len(results), MAX_ROWS_SHOWN),
        download_href=download_href,
        download_name=download_name,
        filename=uploaded_file.filename,
    )


@app.route("/batch/template")
def batch_template():
    """
    Download app/static/batch_template.csv: 10 example houses with the five required columns.
    Six are real readings from the test set (3 occupied, 3 empty) and four are imagined households,
    two of them deliberately tricky (people asleep in the dark, an empty room in bright sunlight).
    """
    return send_from_directory(app.static_folder, "batch_template.csv", as_attachment=True,
                               download_name="batch_template.csv", mimetype="text/csv")


@app.errorhandler(413)
def file_too_large(error):
    return batch_page(error=f"The file is larger than {MAX_UPLOAD_MB} MB."), 413
