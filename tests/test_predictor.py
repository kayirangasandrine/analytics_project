"""Tests for the OccupancyPredictor class (uses the real saved model)."""
from pathlib import Path

import pytest

from src.predictor import InvalidInputError, OccupancyPredictor

# Real rows from data/raw/datatraining.txt
OCCUPIED_ROW = {"Temperature": 21.6, "Humidity": 24.39, "Light": 473.0,
                "CO2": 812.0, "HumidityRatio": 0.003888}
EMPTY_ROW = {"Temperature": 19.945, "Humidity": 18.84, "Light": 0.0,
             "CO2": 436.5, "HumidityRatio": 0.002707}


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


def test_missing_model_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        OccupancyPredictor(model_path=Path("models/does_not_exist.pkl"))
