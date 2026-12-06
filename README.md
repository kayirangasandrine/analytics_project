# Smart Home Occupancy Detection Using Machine Learning for Energy Management

**Student:** Sandrine Kayiranga Uwamahoro (skayiran) · **Course:** 04-638 A, Programming for Data Analytics · Carnegie Mellon University Africa

This project predicts whether a room is **occupied (1)** or **unoccupied (0)** from five environmental sensor readings.
A Flask website uses the trained model to recommend energy-saving actions, such as switching off unnecessary lights
and adjusting the air-conditioning when a room appears empty. Essential appliances such as the refrigerator are never affected.

> **Limitation:** the data comes from an **office room**, not a family home, and contains **no electricity measurements**.
> The app shows occupancy-based *recommendations*. It does not measure energy savings or control real appliances.

## 1. Dataset

- **Source:** [UCI Occupancy Detection Dataset](https://archive.ics.uci.edu/dataset/357/occupancy-detection) (Candanedo & Feldheim, 2016), CC BY 4.0
- One reading per minute, February 2015, three files:

| File | Role | Period | Rows | Occupied |
|---|---|---|---|---|
| `datatraining.txt` | Training + cross-validation | 4–10 Feb | 8,143 | 21.2% |
| `datatest.txt` | Validation (compare tuned models) | 2–4 Feb | 2,665 | 36.5% |
| `datatest2.txt` | Final test (used once) | 11–18 Feb | 9,752 | 21.0% |

**Features (in this order):** `Temperature` (°C), `Humidity` (%), `Light` (lux), `CO2` (ppm), `HumidityRatio` (kg/kg)
**Target:** `Occupancy` (0 = Unoccupied, 1 = Occupied)

## 2. Project structure

```text
analytics_project/
|-- data/
|   |-- raw/                        original UCI files (never modified)
|   `-- processed/                  cleaned train/val/test CSV files
|-- notebooks/
|   `-- exploratory_analysis.ipynb  the only notebook: EDA -> preprocessing -> tuning -> evaluation -> saves the model
|-- src/                            reusable code used by the API and the tests
|   |-- __init__.py                 shared settings: paths, feature names, valid ranges
|   |-- data_loader.py              DataLoader
|   |-- validator.py                DataValidator
|   |-- preprocessing.py            clean_dataset(), split_features_target(), build_pipeline()
|   |-- models.py                   ModelTrainer
|   |-- evaluation.py               ModelEvaluator
|   `-- pipeline.py                 save/load the model, OccupancyPredictor
|-- models/
|   `-- final_model.pkl             the only saved model (written by the notebook, loaded by the app)
|-- app/
|   `-- main.py                     Flask routes (pages in templates/, CSS/JS in static/)
|-- tests/
|   `-- test_pipeline.py            pytest tests
|-- requirements.txt
|-- README.md
`-- run.py                          start the website
```

## 3. Classes and modules

| Class / module | Responsibility |
|---|---|
| `DataLoader` (`data_loader.py`) | Downloads the UCI zip (only if missing), reads the raw files, saves and loads processed CSVs. Raises a clear error if a file is missing. |
| `DataValidator` (`validator.py`) | Checks that each of the five values is present, numeric, finite and physically possible. Returns per-field error messages. Also counts missing/impossible values in a DataFrame. |
| `preprocessing.py` | `clean_dataset()` applies fixed rules (sort by time, drop `date`, mark impossible values as missing). `build_pipeline()` creates imputer → scaler → model. |
| `ModelTrainer` (`models.py`) | Defines the three candidates and their search spaces and tunes them with `GridSearchCV` and `TimeSeriesSplit`. |
| `ModelEvaluator` (`evaluation.py`) | Calculates accuracy, precision, recall, F1 and the confusion matrix, compares models on the validation set and selects the best one (highest F1, recall breaks ties). |
| `pipeline.py` | `build_model_info()` describes the chosen model. `save_model()` / `load_model()` store the pipeline and its description together in `final_model.pkl`. `app/main.py` loads that file once at startup with `joblib.load` and hands the model to `OccupancyPredictor`, which validates new input (it **contains** a `DataValidator`, which is composition) and returns the prediction with a recommendation. |

```text
  notebooks/exploratory_analysis.ipynb                   Flask app (app/main.py)
                │                                                  │
  DataLoader ──►│ clean_dataset()                                  ▼
                ▼                                         OccupancyPredictor
          ModelTrainer ──► build_pipeline()                 │           │
                │                                           │ has-a     │ loads
          ModelEvaluator                                    ▼           │
                │                                     DataValidator     │
                └────────► models/final_model.pkl ◄─────────────────────┘
```

## 4. Setup

```bash
# From the analytics_project folder
python -m venv myenv
myenv\Scripts\activate            # Windows
# source myenv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

## 5. Explore the data, train and save the model (one notebook)

Everything up to the saved model happens in **one self-contained notebook**, `notebooks/exploratory_analysis.ipynb`.
It imports only standard libraries (pandas, numpy, matplotlib, seaborn, scikit-learn, joblib), not the project's `src` code:

1. Import libraries and set the paths, feature names and valid ranges
2. Load the raw data from the three files already in `data/raw/`
3. EDA: structure, data quality, class balance, distributions, outliers, sensors by occupancy, correlation, time patterns
4. Preprocessing (saved to `data/processed/`)
5. Split into X and y for the time-based training, validation and test sets
6. Model training: three models tuned with `GridSearchCV` and `TimeSeriesSplit`
7. Model evaluation on the validation set, against a majority-class baseline
8. Model selection (highest F1, recall breaks ties) and one final evaluation on the untouched test set
9. **Save `models/final_model.pkl`**: the fitted pipeline together with its name, parameters and scores

That file is the only saved model, and it is the one the API loads. Open the notebook in Jupyter or VS Code and run
all cells, or run it from the command line:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace exploratory_analysis.ipynb
```

## 6. Run the website

```bash
python run.py
```

Open **http://127.0.0.1:8000**. The **Predict** page has a form with the five sensor values. The **Example** buttons fill in
real rows from the training file. Clicking **Predict Occupancy** sends the values to the API with `fetch()` and shows the result.

### API

The app loads the saved model `models/final_model.pkl` **once, when it starts**, and every prediction is made by that
saved pipeline. The app never trains anything; to change the model, re-run the notebook and restart the app.

| Method | URL | Purpose |
|---|---|---|
| GET | `/` | Home page |
| GET | `/predict` | Prediction page (form) |
| POST | `/predict` | JSON API: the five sensor values in, the prediction out (used by the form) |
| GET | `/health` | `{"status": "healthy", "model_loaded": true}` |
| GET | `/batch` | Batch prediction page: upload a CSV or Excel file |
| POST | `/batch` | The uploaded file in, a prediction for every row out (table, summary and CSV download) |
| GET | `/batch/template` | Download a CSV template (`app/static/batch_template.csv`): 10 example houses with the five required columns |

### Batch prediction (many houses at once)

The **Batch** page predicts occupancy for many houses or rooms in one go. Upload a `.csv` or `.xlsx` file
(up to 5 MB and 10,000 rows) with one row per house and the five columns `Temperature`, `Humidity`, `Light`, `CO2`
and `HumidityRatio`. Column names are matched loosely (`humidity ratio` or `co2` also work), and other columns,
such as a house name, are kept. Every row is checked by `DataValidator`, and all valid rows are predicted in one call
to the loaded model (`OccupancyPredictor.predict_table()`). A row with a missing or impossible value is marked
"Not predicted" with the reason, and the other rows are still predicted. The page shows a summary and the first
200 rows; **Download all results (CSV)** gives every row with `Prediction`, `Status`, `Probability occupied`,
`Recommendation` and `Error`. The uploaded file is read in memory and never saved on the server.

Status codes: **200** prediction returned, **400** missing/invalid values (the `fields` key says which),
**503** model not loaded, **500** unexpected error.

**Recorded requests to the running server** (`python run.py`, then `curl`):

```text
GET /health
-> 200 {"model_loaded": true, "status": "healthy"}

POST /predict {"Temperature": 21.76, "Humidity": 31.13, "Light": 437.33, "CO2": 1029.67, "HumidityRatio": 0.00502}
   (real test-file row, 11 Feb 14:48, labelled occupied)
-> 200 {"prediction": 1, "probability_occupied": 0.991, "status": "Occupied",
        "recommendation": "The room appears to be occupied. Normal comfort and lighting settings may be maintained."}

POST /predict {"Temperature": 20.5, "Humidity": 32.79, "Light": 0, "CO2": 649.67, "HumidityRatio": 0.004893}
   (real test-file row, 15 Feb 18:46, labelled unoccupied)
-> 200 {"prediction": 0, "probability_occupied": 0.0016, "status": "Unoccupied",
        "recommendation": "The room appears to be empty. Consider switching off unnecessary lighting and adjusting AC settings."}

POST /predict {"Temperature": 23.5, "Humidity": 45.0, "Light": 350.0, "CO2": 650.0, "HumidityRatio": 0.004}
   (made-up example; Humidity 45% is above the highest training value)
-> 200 {"prediction": 0, "probability_occupied": 0.1419, "status": "Unoccupied", "recommendation": "The room appears to be empty. ..."}

POST /predict {"Temperature": "hot", "Humidity": 150, "Light": -5, "HumidityRatio": 0.004}
-> 400 {"error": "Some sensor values are missing or invalid.",
        "fields": {"CO2": "This value is required.", "Humidity": "Must be between 0 and 100.",
                   "Light": "Must be between 0 and 5000.", "Temperature": "Must be a number."}}
```

## 7. Tests

```bash
python -m pytest -v
```

`tests/test_pipeline.py` has 28 tests. They cover valid input, missing values, invalid numbers, the `clean_dataset()` function,
the evaluation (baseline F1 = 0, best-model selection), saving and loading the model, the `OccupancyPredictor` class
(output format, real occupied/empty rows, missing model file), every Flask route and batch uploads (CSV, Excel, bad rows, missing columns), including a check that the API's
answers match predictions made directly with `final_model.pkl`.
Last run: **28 passed**.

## 8. Method and results

**Preprocessing.** No missing, duplicate or impossible values were found. Outliers (e.g. 1,063 high CO2 readings, 81.8% of
them occupied) are real and are kept. The `date` column is dropped because occupancy follows the office timetable
(never on weekends, only 7–18 h); a date feature would teach the model the timetable, not the sensors.
Median imputation and `StandardScaler` sit **inside the pipeline**, so they are fitted on training data only.

**Tuning.** `GridSearchCV` with `TimeSeriesSplit(n_splits=2, gap=60)`: each fold trains on earlier minutes and validates on
later ones, with a one-hour gap. With 3 or more folds, one fold falls entirely on the 7–8 Feb weekend, which has no occupied
minutes, so F1 would be 0 there for every model. Two folds keep occupied minutes in both (181 and 588).

| Model | Search space | Best parameters | CV F1 | CV recall | CV precision |
|---|---|---|---|---|---|
| Logistic Regression | C ∈ {0.01, 0.1, 1, 10}, class_weight ∈ {None, balanced} | C = 10, balanced | **0.9753** | 0.9991 | 0.9529 |
| SVM (RBF) | C ∈ {0.1, 1, 10}, gamma ∈ {scale, 0.1}, class_weight | C = 0.1, gamma = 0.1, None | 0.7636 | 0.8044 | 0.8098 |
| Random Forest | n_estimators ∈ {100, 200}, max_depth ∈ {5, 10, None}, min_samples_leaf ∈ {1, 5} | 100 trees, max_depth 5, leaf 1 | 0.8620 | 0.9983 | 0.7831 |

**Validation set (model selection: highest F1, recall as tie-breaker)**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 0.9786 | 0.9463 | **0.9979** | **0.9715** |
| SVM | 0.9782 | 0.9463 | 0.9969 | 0.9709 |
| Random Forest | 0.9606 | 0.9464 | 0.9455 | 0.9460 |
| Baseline (always unoccupied) | 0.6353 | 0 | 0 | 0 |

**Final test (used once, after selection): Logistic Regression**: accuracy **0.9917**, precision **0.9672**,
recall **0.9941**, F1 **0.9805**. Confusion matrix: 7,634 true empty, 69 false alarms, 12 missed occupied minutes, 2,037 true occupied.

**Limitations.** One office over about two weeks; no electricity data; the model relies heavily on Light (largest coefficient),
so people sitting in the dark or sunlight in an empty room could cause errors. A real system should wait for several
consecutive "empty" predictions and keep a manual override.

## References

1. Candanedo, L. (2016). *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N
2. Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. *Energy and Buildings, 112*, 28–39.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR, 12*, 2825–2830.
