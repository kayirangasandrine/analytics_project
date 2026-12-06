"""
Tests for the whole project: input validation, cleaning, evaluation, saving/loading the model,
predictions and the Flask API. Run from the project folder with:

    pytest
"""
import io
import math
import sys
from pathlib import Path

# Let the tests import "src" and "app" from the project folder, however pytest is started
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from app.main import app
from src.evaluation import ModelEvaluator
from src.pipeline import InvalidInputError, OccupancyPredictor, load_model, save_model
from src.preprocessing import clean_dataset
from src.validator import DataValidator

VALID_READING = {"Temperature": 23.5, "Humidity": 45.0, "Light": 350.0,
                 "CO2": 650.0, "HumidityRatio": 0.004}

# Real rows from data/raw/datatraining.txt
OCCUPIED_ROW = {"Temperature": 21.6, "Humidity": 24.39, "Light": 473.0,
                "CO2": 812.0, "HumidityRatio": 0.003888}
EMPTY_ROW = {"Temperature": 19.945, "Humidity": 18.84, "Light": 0.0,
             "CO2": 436.5, "HumidityRatio": 0.002707}


# ------------------------------ DataValidator ------------------------------

def test_valid_input_has_no_errors():
    values, errors = DataValidator().validate_input(VALID_READING)
    assert errors == {}
    assert values == VALID_READING


def test_numbers_sent_as_text_are_accepted():
    reading = {name: str(value) for name, value in VALID_READING.items()}
    values, errors = DataValidator().validate_input(reading)
    assert errors == {}
    assert values["CO2"] == 650.0


def test_missing_values_are_reported():
    reading = dict(VALID_READING)
    del reading["CO2"]            # key missing
    reading["Light"] = ""         # key present but empty
    values, errors = DataValidator().validate_input(reading)
    assert set(errors) == {"CO2", "Light"}
    assert "required" in errors["CO2"]


def test_invalid_numbers_are_rejected():
    bad_values = {
        "Temperature": "hot",          # not a number
        "Humidity": 150,               # above 100 %
        "Light": -5,                   # negative light is impossible
        "CO2": math.nan,               # not a real number
        "HumidityRatio": True,         # a boolean, not a measurement
    }
    values, errors = DataValidator().validate_input(bad_values)
    assert values == {}
    assert set(errors) == set(bad_values)


def test_input_that_is_not_a_dictionary_is_rejected():
    values, errors = DataValidator().validate_input([23.5, 45.0])
    assert values == {}
    assert "input" in errors


# ------------------------------ Preprocessing ------------------------------

def test_clean_dataset_keeps_features_and_marks_impossible_values():
    raw = pd.DataFrame({
        "date": ["2015-02-04 17:52:00", "2015-02-04 17:51:00"],   # out of order on purpose
        "Temperature": [23.0, 23.1],
        "Humidity": [27.0, 500.0],                                  # 500 % is impossible
        "Light": [400.0, 410.0],
        "CO2": [700.0, 710.0],
        "HumidityRatio": [0.0047, 0.0048],
        "Occupancy": [1, 1],
    })
    clean = clean_dataset(raw)
    assert list(clean.columns) == ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]
    assert clean["Temperature"].tolist() == [23.1, 23.0]   # sorted by time
    assert math.isnan(clean.loc[0, "Humidity"])            # impossible value -> missing


# ------------------------------- Evaluation -------------------------------

def test_majority_baseline_scores_zero_f1():
    X = pd.DataFrame({"x": range(10)})
    y = pd.Series([0] * 8 + [1] * 2)
    baseline = DummyClassifier(strategy="most_frequent").fit(X, y)
    metrics = ModelEvaluator.evaluate(baseline, X, y)
    assert metrics["Accuracy"] == 0.8          # looks good...
    assert metrics["F1-score"] == 0.0          # ...but never finds an occupied room


def test_select_best_uses_f1_then_recall():
    table = pd.DataFrame([
        {"Model": "A", "F1-score": 0.90, "Recall": 0.99},
        {"Model": "B", "F1-score": 0.95, "Recall": 0.90},
        {"Model": "C", "F1-score": 0.95, "Recall": 0.97},
    ])
    assert ModelEvaluator.select_best(table) == "C"


# ------------------------- Saving and loading the model -------------------------

def test_saved_model_keeps_pipeline_and_info(tmp_path):
    X = pd.DataFrame({"x": range(4)})
    model = DummyClassifier(strategy="most_frequent").fit(X, [0, 0, 0, 1])
    path = save_model(model, {"model_name": "Dummy"}, model_path=tmp_path / "model.pkl")
    loaded_model, info = load_model(path)
    assert info == {"model_name": "Dummy"}
    assert loaded_model.predict(X).tolist() == [0, 0, 0, 0]


# --------------------- OccupancyPredictor (real saved model) ---------------------

@pytest.fixture(scope="module")
def predictor():
    return OccupancyPredictor()


def test_prediction_has_the_expected_format(predictor):
    result = predictor.predict(OCCUPIED_ROW)
    assert result["prediction"] in (0, 1)
    assert result["status"] in ("Occupied", "Unoccupied")
    assert isinstance(result["recommendation"], str)
    assert 0.0 <= result["probability_occupied"] <= 1.0


def test_bright_room_with_high_co2_is_occupied(predictor):
    result = predictor.predict(OCCUPIED_ROW)
    assert result["prediction"] == 1
    assert result["status"] == "Occupied"


def test_dark_room_with_outdoor_co2_is_unoccupied(predictor):
    result = predictor.predict(EMPTY_ROW)
    assert result["prediction"] == 0
    assert "switching off" in result["recommendation"]


def test_invalid_input_raises_an_error(predictor):
    with pytest.raises(InvalidInputError) as error_info:
        predictor.predict({"Temperature": 22.0})
    assert "CO2" in error_info.value.errors


def test_saved_model_describes_itself(predictor):
    assert predictor.info["features"] == ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
    assert set(predictor.info["test_metrics"]) == {"Accuracy", "Precision", "Recall", "F1-score"}


def test_missing_model_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        OccupancyPredictor(model_path=Path("models/does_not_exist.pkl"))


# --------------------------------- Flask API ---------------------------------

@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "healthy", "model_loaded": True}


def test_pages_load(client):
    assert client.get("/").status_code == 200
    assert client.get("/predict").status_code == 200


def test_predict_returns_a_prediction(client):
    response = client.post("/predict", json=OCCUPIED_ROW)
    data = response.get_json()
    assert response.status_code == 200
    assert data["prediction"] == 1
    assert data["status"] == "Occupied"
    assert "recommendation" in data


def test_missing_value_returns_400_with_field_errors(client):
    reading = dict(OCCUPIED_ROW)
    del reading["CO2"]
    response = client.post("/predict", json=reading)
    assert response.status_code == 400
    assert "CO2" in response.get_json()["fields"]


def test_body_that_is_not_json_returns_400(client):
    response = client.post("/predict", data="not json", content_type="text/plain")
    assert response.status_code == 400


def test_api_uses_the_saved_model_file(client):
    # The API's answer must equal a prediction made directly with models/final_model.pkl
    pipeline, _ = load_model()
    expected = int(pipeline.predict(pd.DataFrame([EMPTY_ROW]))[0])
    assert client.post("/predict", json=EMPTY_ROW).get_json()["prediction"] == expected


def test_only_the_expected_routes_exist(client):
    routes = {(rule.rule, method) for rule in app.url_map.iter_rules() if rule.endpoint != "static"
              for method in rule.methods - {"HEAD", "OPTIONS"}}
    assert routes == {("/", "GET"), ("/predict", "GET"), ("/predict", "POST"), ("/health", "GET"),
                      ("/batch", "GET"), ("/batch", "POST"), ("/batch/template", "GET")}


# ----------------------------- Batch prediction -----------------------------

def upload(client, content, filename):
    """POST a file to /batch the way the upload form does."""
    return client.post("/batch", data={"file": (io.BytesIO(content), filename)},
                       content_type="multipart/form-data")


def test_predict_table_predicts_good_rows_and_explains_bad_ones(predictor):
    table = pd.DataFrame([{"House": "A", **OCCUPIED_ROW}, {"House": "B", **EMPTY_ROW},
                          {"House": "C", **{**EMPTY_ROW, "Humidity": 150}}])
    results = predictor.predict_table(table)
    assert results["House"].tolist() == ["A", "B", "C"]                    # extra columns are kept
    assert results["Status"].tolist() == ["Occupied", "Unoccupied", ""]
    assert results["Error"].iloc[2].startswith("Humidity:")
    # Same answers as predicting the rows one by one
    assert results["Probability occupied"].iloc[0] == predictor.predict(OCCUPIED_ROW)["probability_occupied"]


def test_batch_page_loads(client):
    assert client.get("/batch").status_code == 200


def test_csv_upload_predicts_every_row(client):
    csv = pd.DataFrame([OCCUPIED_ROW, EMPTY_ROW, {**EMPTY_ROW, "CO2": ""}]).to_csv(index=False).encode()
    response = upload(client, csv, "houses.csv")
    page = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "Results for" in page and "houses_predictions.csv" in page
    assert page.count(">Occupied</span>") == 1 and page.count(">Unoccupied</span>") == 1
    assert "Not predicted" in page and "CO2: This value is required." in page


def test_excel_upload_with_loose_column_names(client):
    table = pd.DataFrame([OCCUPIED_ROW]).rename(columns={"HumidityRatio": "humidity ratio", "CO2": "co2"})
    buffer = io.BytesIO()
    table.to_excel(buffer, index=False)
    response = upload(client, buffer.getvalue(), "houses.xlsx")
    assert response.status_code == 200
    assert ">Occupied</span>" in response.get_data(as_text=True)


def test_upload_problems_are_reported(client):
    missing_column = pd.DataFrame([OCCUPIED_ROW]).drop(columns="Light").to_csv(index=False).encode()
    response = upload(client, missing_column, "houses.csv")
    assert response.status_code == 400 and "Missing column(s): Light" in response.get_data(as_text=True)

    response = upload(client, b"some text", "notes.txt")
    assert response.status_code == 400 and "Please upload a .csv or .xlsx" in response.get_data(as_text=True)

    response = client.post("/batch", data={}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_template_can_be_uploaded_as_it_is(client):
    template = client.get("/batch/template")
    assert template.status_code == 200 and "attachment" in template.headers["Content-Disposition"]
    response = upload(client, template.data, "batch_template.csv")
    assert response.status_code == 200 and "Rows with errors" in response.get_data(as_text=True)
