"""
ModelTrainer: defines the three candidate models and tunes them with time-based cross-validation.
"""
import time

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.svm import SVC

from src import CV_SPLITS, RANDOM_STATE
from src.preprocessing import build_pipeline

# Metrics calculated during cross-validation. "Positive" = Occupied (1).
CV_SCORING = ["accuracy", "precision", "recall", "f1"]


class ModelTrainer:
    """Tunes each candidate model with GridSearchCV on the training data only."""

    def __init__(self, cv_splits=CV_SPLITS, random_state=RANDOM_STATE):
        self.random_state = random_state
        # TimeSeriesSplit always trains on earlier minutes and validates on later ones.
        # gap=60 leaves one hour between them, because neighbouring minutes are almost identical.
        self.cv = TimeSeriesSplit(n_splits=cv_splits, gap=60)
        self.candidates = self._define_candidates()
        self._searches = {}          # model name -> fitted GridSearchCV object

    def _define_candidates(self):
        """Return {model name: (classifier, hyperparameter grid)}."""
        # "model__" means "this setting belongs to the step called 'model' in the Pipeline"
        return {
            "Logistic Regression": (
                LogisticRegression(max_iter=1000, random_state=self.random_state),
                {"model__C": [0.01, 0.1, 1, 10],
                 "model__class_weight": [None, "balanced"]},
            ),
            "SVM": (
                SVC(kernel="rbf", random_state=self.random_state),
                {"model__C": [0.1, 1, 10],
                 "model__gamma": ["scale", 0.1],
                 "model__class_weight": [None, "balanced"]},
            ),
            "Random Forest": (
                RandomForestClassifier(random_state=self.random_state, n_jobs=-1),
                {"model__n_estimators": [100, 200],
                 "model__max_depth": [5, 10, None],
                 "model__min_samples_leaf": [1, 5]},
            ),
        }

    def tune_models(self, X_train, y_train):
        """Run GridSearchCV for every candidate, using the training data only."""
        for name, (classifier, param_grid) in self.candidates.items():
            search = GridSearchCV(
                estimator=build_pipeline(classifier),
                param_grid=param_grid,
                scoring=CV_SCORING,
                refit="f1",          # the best settings are chosen by occupied-class F1
                cv=self.cv,
                n_jobs=-1,
            )
            start = time.time()
            search.fit(X_train, y_train)
            seconds = time.time() - start

            self._searches[name] = search
            print(f"{name:20s} best CV F1 = {search.best_score_:.4f}  ({seconds:.1f} s)")

    def get_best_estimator(self, name):
        """Return the tuned pipeline for one model (refitted on all training data)."""
        if name not in self._searches:
            raise KeyError(f"'{name}' has not been tuned yet. Call tune_models() first.")
        return self._searches[name].best_estimator_

    @property
    def tuned_models(self):
        """{model name: tuned pipeline} for every model tuned so far."""
        return {name: self.get_best_estimator(name) for name in self._searches}

    def cv_results_table(self):
        """One row per model: best hyperparameters and their mean cross-validation scores."""
        rows = []
        for name, search in self._searches.items():
            best = search.best_index_
            results = search.cv_results_
            row = {"Model": name}
            for metric in CV_SCORING:
                row[f"CV {metric}"] = results[f"mean_test_{metric}"][best]
            row["CV f1 std"] = results["std_test_f1"][best]
            # Remove the "model__" prefix so the parameters are easier to read
            row["Best parameters"] = {key.replace("model__", ""): value
                                      for key, value in search.best_params_.items()}
            rows.append(row)
        return pd.DataFrame(rows)
