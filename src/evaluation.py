"""
ModelEvaluator: scores models, compares them on the validation set and picks the best one.
"""
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1-score"]


class ModelEvaluator:
    """Measures performance with metrics that suit imbalanced classes (occupied = positive)."""

    @staticmethod
    def evaluate(model, X, y):
        """Return accuracy, precision, recall, F1 and the confusion matrix for one dataset."""
        predictions = model.predict(X)
        return {
            "Accuracy": accuracy_score(y, predictions),
            "Precision": precision_score(y, predictions, zero_division=0),
            "Recall": recall_score(y, predictions, zero_division=0),
            "F1-score": f1_score(y, predictions, zero_division=0),
            "Confusion matrix": confusion_matrix(y, predictions).tolist(),
        }

    def compare(self, models, X, y):
        """Score every model in {name: fitted model} on the same data. One row per model."""
        rows = []
        for name, model in models.items():
            metrics = self.evaluate(model, X, y)
            metrics.pop("Confusion matrix")
            rows.append({"Model": name, **metrics})
        return pd.DataFrame(rows)

    @staticmethod
    def select_best(comparison_table):
        """Pick the model with the highest F1-score (recall breaks ties)."""
        ranked = comparison_table.sort_values(["F1-score", "Recall"], ascending=False)
        return ranked.iloc[0]["Model"]
