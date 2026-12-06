"""Tests for the DataValidator class and the clean_dataset() function."""
import math

import pandas as pd

from src.preprocessing import clean_dataset
from src.validator import DataValidator

VALID_READING = {"Temperature": 23.5, "Humidity": 45.0, "Light": 350.0,
                 "CO2": 650.0, "HumidityRatio": 0.004}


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
    validator = DataValidator()
    bad_values = {
        "Temperature": "hot",          # not a number
        "Humidity": 150,               # above 100 %
        "Light": -5,                   # negative light is impossible
        "CO2": math.nan,               # not a real number
        "HumidityRatio": True,         # a boolean, not a measurement
    }
    values, errors = validator.validate_input(bad_values)
    assert values == {}
    assert set(errors) == set(bad_values)


def test_input_that_is_not_a_dictionary_is_rejected():
    values, errors = DataValidator().validate_input([23.5, 45.0])
    assert values == {}
    assert "input" in errors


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
