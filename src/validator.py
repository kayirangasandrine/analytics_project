"""
DataValidator: checks sensor values before they reach the model.
"""
import math

from src import FEATURES, VALID_RANGES


class DataValidator:
    """Checks that sensor readings are present, numeric and physically possible."""

    def __init__(self, features=FEATURES, valid_ranges=VALID_RANGES):
        self.features = features
        self.valid_ranges = valid_ranges

    def check_value(self, name, raw_value):
        """
        Check one sensor value.
        Returns (number, None) if it is valid, or (None, error_message) if not.
        """
        # An empty cell in an uploaded CSV/Excel file arrives as NaN, so treat it as missing too
        is_nan = isinstance(raw_value, float) and math.isnan(raw_value)
        if raw_value is None or is_nan or str(raw_value).strip() == "":
            return None, "This value is required."

        # True/False would silently become 1.0/0.0, so reject them explicitly
        if isinstance(raw_value, bool):
            return None, "Must be a number, not true/false."

        try:
            number = float(raw_value)
        except (TypeError, ValueError):
            return None, "Must be a number."

        if math.isnan(number) or math.isinf(number):
            return None, "Must be a real number."

        low, high = self.valid_ranges[name]
        if number < low or number > high:
            return None, f"Must be between {low:g} and {high:g}."

        return number, None

    def validate_input(self, data):
        """
        Check all five sensor values in a dictionary (for example, a JSON request).
        Returns (values, errors): two dictionaries keyed by feature name.
        The input is valid only if errors is empty.
        """
        if not isinstance(data, dict):
            return {}, {"input": "Sensor values must be sent as a JSON object."}

        values = {}
        errors = {}
        for name in self.features:
            number, error = self.check_value(name, data.get(name))
            if error is None:
                values[name] = number
            else:
                errors[name] = error
        return values, errors

    def check_dataframe(self, df):
        """Count missing and out-of-range values in each feature column of a DataFrame."""
        report = {}
        for name in self.features:
            low, high = self.valid_ranges[name]
            column = df[name]
            report[name] = {
                "missing": int(column.isnull().sum()),
                "out_of_range": int(((column < low) | (column > high)).sum()),
            }
        return report
