# **Smart Home Occupancy Detection Using Machine Learning for Energy Management**

**Student:** Sandrine Kayiranga Uwamahoro (skayiran)

**Course:** 04-638 A, Programming for Data Analytics · Carnegie Mellon University Africa

**Repository:** https://github.com/kayirangasandrine/analytics_project

**Live website:** **https://analytics-project-zn6k.onrender.com/**

> 🌐 **Try it online, no installation needed:** open the [live website](https://analytics-project-zn6k.onrender.com/),
> go to **Predict** and click an **Example** button. It is hosted on Render's free plan, so the **first visit after a
> quiet period can take up to a minute** while the server wakes up. After that it responds normally.

This project predicts whether a room is **occupied (1)** or **unoccupied (0)** from five environmental sensor readings:
temperature, humidity, light, CO2 and humidity ratio. A Flask website uses the trained model to recommend energy-saving
actions, such as switching off unnecessary lights and adjusting the air-conditioning when a room appears empty.
Essential appliances such as the refrigerator are never affected.

> **Limitation:** the data comes from an **office room**, not a family home, and contains **no electricity measurements**.
> The app shows occupancy-based *recommendations*. It does not measure energy savings or control real appliances.

---

## Contents

1. [Quick start](#1-quick-start)
2. [What you need](#2-what-you-need)
3. [Get the project (clone or download)](#3-get-the-project-clone-or-download)
4. [Option A: Run with Docker](#4-option-a-run-with-docker)
5. [Option B: Run without Docker (Python)](#5-option-b-run-without-docker-python)
6. [Using the website and the API](#6-using-the-website-and-the-api)
7. [Retrain the model (notebook)](#7-retrain-the-model-notebook)
8. [Run the tests](#8-run-the-tests)
9. [Project structure](#9-project-structure)
10. [Classes and modules](#10-classes-and-modules)
11. [Dataset](#11-dataset)
12. [Method and results](#12-method-and-results)
13. [Troubleshooting](#13-troubleshooting)
14. [References](#references)

---

## 1. Quick start

**Just want to see it?** Use the deployed version at **https://analytics-project-zn6k.onrender.com/**. Nothing to install.

| Page | Live link |
|---|---|
| Home | https://analytics-project-zn6k.onrender.com/ |
| Predict | https://analytics-project-zn6k.onrender.com/predict |
| Batch | https://analytics-project-zn6k.onrender.com/batch |
| Health check | https://analytics-project-zn6k.onrender.com/health |

**To run it on your own computer**, follow the steps below. The trained model (`models/final_model.pkl`) and the data
are already in the repository, so you can run the website straight after cloning. There is **no need to train anything first**.

```bash
git clone https://github.com/kayirangasandrine/analytics_project.git
cd analytics_project
```

Then choose **one** of the two options:

| | **Option A: Docker** | **Option B: Python** |
|---|---|---|
| You need | Docker Desktop | Python 3.11 |
| Commands | `docker build -t smart-home-occupancy .`<br>`docker run -d --name smart-home-app -p 5000:5000 smart-home-occupancy` | `python -m venv myenv`<br>activate it (see section 5)<br>`pip install -r requirements.txt`<br>`python run.py` |
| Open in browser | http://localhost:5000 | http://127.0.0.1:8000 |
| Web server | Gunicorn (production server) | Flask development server |
| Can also run the notebook and the tests | No (website only) | Yes |
| Full instructions | [Section 4](#4-option-a-run-with-docker) | [Section 5](#5-option-b-run-without-docker-python) |

Both options use the same code and the same saved model, so they give the same predictions.

---

## 2. What you need

| Tool | Needed for | Check that it is installed |
|---|---|---|
| [Git](https://git-scm.com/downloads) | Cloning the project (optional: you can also download a ZIP) | `git --version` |
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Option A only | `docker --version` |
| [Python **3.11**](https://www.python.org/downloads/) | Option B only (also the notebook and the tests) | `python --version` (Windows) or `python3 --version` (macOS/Linux) |
| A web browser with internet access | Viewing the website. Bootstrap, icons, the font and the photos load from the internet | n/a |

**Why Python 3.11?** The model was trained and saved with Python 3.11 and scikit-learn 1.9.1. The pinned packages in
`requirements.txt` need Python 3.11 or newer, and 3.11 is the version that has been tested.
On Windows, tick **"Add python.exe to PATH"** in the Python installer.

---

## 3. Get the project (clone or download)

### Option 1: Clone with Git (recommended)

Open a terminal (Windows: **PowerShell** or **Command Prompt**; macOS/Linux: **Terminal**), go to the folder where you
want the project, and run:

```bash
git clone https://github.com/kayirangasandrine/analytics_project.git
cd analytics_project
```

| Command | What it does |
|---|---|
| `git clone <url>` | Downloads the whole project, including its history, into a new folder called `analytics_project` |
| `cd analytics_project` | Moves into that folder. **Every command in this README is run from this folder** |

If the repository is private, GitHub asks you to sign in. The repository owner must first add you as a collaborator
(GitHub → repository → *Settings* → *Collaborators*).

### Option 2: Download a ZIP (no Git needed)

1. Open https://github.com/kayirangasandrine/analytics_project
2. Click the green **Code** button → **Download ZIP**
3. Unzip it, then open a terminal inside the unzipped folder (it may be called `analytics_project-main`)

### Get the latest version later

If you cloned the project, update your copy with:

```bash
git pull
```

If you use Docker, build the image again after pulling (see [After changing the code](#after-changing-the-code-or-the-model)).

### Check that you have everything

The folder should contain `app/`, `src/`, `models/final_model.pkl`, `data/`, `notebooks/`, `tests/`, `Dockerfile`,
`requirements.txt`, `requirements-docker.txt` and `run.py`. The virtual environment (`myenv/`) is **not** in the
repository; you create it yourself in Option B.

---

## 4. Option A: Run with Docker

Docker packages the website, its Python packages and the trained model into one **image**. Anyone with Docker can run
the app without installing Python or any packages. One container is enough: Flask serves the pages, the CSS/JS and
the API together.

Two words are used below:

- An **image** is a packaged snapshot of the app: Python, the packages, the code and the model. You **build** it once.
- A **container** is a running copy of an image. You **run** it, stop it and start it again.

Running the app in Docker on your computer is **not** the same as putting it online: it runs only on your own machine.
The public version is deployed separately on Render: https://analytics-project-zn6k.onrender.com/

### How it works

```text
Your browser:  http://localhost:5000   (Home, Predict, Batch, Health)
     │    ▲      Bootstrap, icons, font and photos are loaded by the browser from the internet
     │    │
     │    │  port 5000 on your computer  <->  port 5000 in the container
     ▼    │
Docker container "smart-home-app"  (built from the image "smart-home-occupancy")
     │
     ├─ Gunicorn web server (2 workers)
     │    └─ Flask app, app/main.py: pages, CSS/JS, JSON API, input validation
     │         └─ OccupancyPredictor, src/pipeline.py
     │              └─ models/final_model.pkl: loaded once at start-up, never retrained
     │
     └─ Answer: Occupied (1) or Unoccupied (0), the probability and an energy-saving recommendation
```

### The three Docker files

| File | What it does |
|---|---|
| `Dockerfile` | The recipe for the image. It starts from Python 3.11 (the version that saved the model), installs the packages in `requirements-docker.txt`, copies `app/`, `src/` and `models/final_model.pkl`, and starts the website with **Gunicorn** on port 5000. Gunicorn is a production web server; `python run.py` uses Flask's development server, which is only meant for testing. It also runs as a normal (non-administrator) user and checks `/health` every 30 seconds. |
| `requirements-docker.txt` | Only the 8 packages the website imports (Flask, Gunicorn, joblib, NumPy, pandas, scikit-learn, SciPy, openpyxl), with the same versions as `requirements.txt`. Jupyter, matplotlib, seaborn and pytest are left out to keep the image smaller. scikit-learn stays at **1.9.1**, the version that saved the model. |
| `.dockerignore` | Files Docker leaves out of the image: the virtual environment, caches, `.git`, `.env`, the notebook, the data and the tests. `models/` is **not** left out, because the website needs the trained model. |

The container **loads** the saved `final_model.pkl`. It never retrains the model.

### Step 1: Install Docker and check that it works

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/). On Windows, keep **Use WSL 2** ticked, and restart if asked.
2. Open Docker Desktop and wait until it says **Engine running**.
3. Open a **new** terminal and run:

```bash
docker --version        # prints the version, e.g. "Docker version 29.10.1"
docker run hello-world  # prints "Hello from Docker!" if Docker can run containers
```

### Step 2: Build the image and run the container

In a terminal inside the `analytics_project` folder:

```bash
# 1. Build the image (the first build downloads Python and the packages, so it takes a few minutes)
docker build -t smart-home-occupancy .

# 2. Run a container from the image in the background
docker run -d --name smart-home-app -p 5000:5000 smart-home-occupancy
```

| Part of the command | Meaning |
|---|---|
| `docker build` | Build an image from the `Dockerfile` |
| `-t smart-home-occupancy` | Name (tag) the image `smart-home-occupancy` |
| `.` | Use the current folder (where the `Dockerfile` is) |
| `docker run` | Start a container from an image |
| `-d` | Run in the background, so the terminal stays free |
| `--name smart-home-app` | Name the container, so you can stop and start it by name |
| `-p 5000:5000` | Connect port 5000 on your computer to port 5000 inside the container |

### Step 3: Check that the container is healthy

Wait about 30 seconds, then run `docker ps`. A healthy container looks like this:

```text
NAMES            STATUS                    PORTS
smart-home-app   Up 35 seconds (healthy)   0.0.0.0:5000->5000/tcp
```

`docker logs smart-home-app` should show the model being loaded by both Gunicorn workers:

```text
Loaded model: Logistic Regression from /app/models/final_model.pkl
Loaded model: Logistic Regression from /app/models/final_model.pkl
[INFO] Starting gunicorn 27.0.1
[INFO] Listening at: http://0.0.0.0:5000 (1)
[INFO] Booting worker with pid: 7
[INFO] Booting worker with pid: 8
```

If STATUS says `(unhealthy)`, or the container is not listed, run `docker ps -a` and `docker logs smart-home-app`
to see why (see [Troubleshooting](#13-troubleshooting)).

### Step 4: Open the website

- Home page: http://localhost:5000
- Predict page: http://localhost:5000/predict
- Batch page: http://localhost:5000/batch
- Health check: http://localhost:5000/health → `{"model_loaded": true, "status": "healthy"}`

To test the API from the terminal, see [section 6](#test-the-api-from-the-terminal) and use port **5000**.

### Everyday Docker commands

| Command | What it does |
|---|---|
| `docker ps` | List running containers and their health |
| `docker ps -a` | List all containers, including stopped ones |
| `docker logs smart-home-app` | Show the app's output |
| `docker stop smart-home-app` | Stop the app |
| `docker start smart-home-app` | Start it again (no need to build again) |
| `docker rm -f smart-home-app` | Delete the container (the image is kept) |
| `docker rmi smart-home-occupancy` | Delete the image (remove the container first) |

### After changing the code or the model

The image is a snapshot taken at build time, so changes (including a `git pull` or a retrained model) only appear
after you build it again and replace the container:

```bash
docker build -t smart-home-occupancy .
docker rm -f smart-home-app
docker run -d --name smart-home-app -p 5000:5000 smart-home-occupancy
```

### Tested

With Docker 29.10.1 (image size 690 MB), the container reached `(healthy)` and both Gunicorn workers loaded the model.
All pages, `/health`, the CSS/JS files, the template download and CSV and Excel batch uploads returned 200.
The example requests in section 6 gave **Occupied (0.991)**, **Unoccupied (0.0016)** and **Unoccupied (0.0038)**,
and the invalid request returned **400** with an error for each field. These are the same answers the app gives without Docker.

---

## 5. Option B: Run without Docker (Python)

Use this option to run the website with Python, and also to run the notebook and the tests.

### Step 1: Create and activate a virtual environment

A virtual environment is a private folder of Python packages for this project only, so it does not affect other projects.
Run these commands inside the `analytics_project` folder.

**Windows (PowerShell):**

```powershell
python -m venv myenv
myenv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```bat
python -m venv myenv
myenv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv myenv
source myenv/bin/activate
```

When it is active, the terminal prompt starts with `(myenv)`. Activate it again each time you open a new terminal.
To leave it, type `deactivate`.

If you have several Python versions on Windows, you can choose 3.11 with `py -3.11 -m venv myenv`.

### Step 2: Install the packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` holds every package with its exact version: the website, the notebook (Jupyter, matplotlib,
seaborn) and the tests (pytest). It takes a few minutes the first time.

### Step 3: Start the website

```bash
python run.py
```

The terminal prints `Loaded model: Logistic Regression from ...models/final_model.pkl`. Open **http://127.0.0.1:8000**.

Keep the terminal open while you use the website. Press **Ctrl + C** in the terminal to stop it.

### Next time

You do not need to install anything again. Open a terminal in the project folder, activate the environment and start the app:

```bash
myenv\Scripts\Activate.ps1      # Windows PowerShell (macOS/Linux: source myenv/bin/activate)
python run.py
```

---

## 6. Using the website and the API

The app loads the saved model `models/final_model.pkl` **once, when it starts**, and every prediction is made by that
saved pipeline. The app never trains anything; to change the model, retrain it (section 7) and restart the app
(or build the Docker image again).

In the addresses below, use **http://127.0.0.1:8000** without Docker, **http://localhost:5000** with Docker, or
**https://analytics-project-zn6k.onrender.com** for the live website.

### Pages

| Page | What you can do |
|---|---|
| **Home** (`/`) | Read about the project and the model's test scores |
| **Predict** (`/predict`) | Type the five sensor values, or click an **Example** button to fill in a real reading, then click **Predict Occupancy**. The page shows Occupied/Unoccupied, the probability and a recommendation |
| **Batch** (`/batch`) | Upload a CSV or Excel file with many houses or rooms and get a prediction for every row |

### Valid input ranges

| Feature | Unit | Allowed range |
|---|---|---|
| `Temperature` | °C | −10 to 60 |
| `Humidity` | % | 0 to 100 |
| `Light` | lux | 0 to 5000 |
| `CO2` | ppm | 0 to 5000 |
| `HumidityRatio` | kg water / kg dry air | 0 to 0.05 |

A missing, non-numeric or out-of-range value is rejected with a message saying which field is wrong.

### API routes

| Method | URL | Purpose |
|---|---|---|
| GET | `/` | Home page |
| GET | `/predict` | Prediction page (form) |
| POST | `/predict` | JSON API: the five sensor values in, the prediction out (used by the form) |
| GET | `/health` | `{"status": "healthy", "model_loaded": true}` |
| GET | `/batch` | Batch prediction page: upload a CSV or Excel file |
| POST | `/batch` | The uploaded file in, a prediction for every row out (table, summary and CSV download) |
| GET | `/batch/template` | Download a CSV template (`app/static/batch_template.csv`): 10 example houses with the five required columns |

Status codes: **200** prediction returned, **400** missing/invalid values (the `fields` key says which),
**503** model not loaded, **500** unexpected error.

### Test the API from the terminal

Replace `http://127.0.0.1:8000` with `http://localhost:5000` if you use Docker, or with
`https://analytics-project-zn6k.onrender.com` to test the live website.
On Windows PowerShell 5, type `curl.exe` instead of `curl`.

```bash
# Health check
curl http://127.0.0.1:8000/health

# Valid: real occupied reading (test file, 11 Feb 14:48) -> "status": "Occupied"
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"Temperature\": 21.76, \"Humidity\": 31.13, \"Light\": 437.33, \"CO2\": 1029.67, \"HumidityRatio\": 0.00502}"

# Valid: real empty reading (test file, 15 Feb 18:46) -> "status": "Unoccupied"
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"Temperature\": 20.5, \"Humidity\": 32.79, \"Light\": 0, \"CO2\": 649.67, \"HumidityRatio\": 0.004893}"

# Valid: dark room with high CO2 -> "status": "Unoccupied"
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"Temperature\": 22.0, \"Humidity\": 27.0, \"Light\": 0, \"CO2\": 1100.0, \"HumidityRatio\": 0.0045}"

# Invalid: HTTP 400 with a message for each wrong field
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"Temperature\": \"hot\", \"Humidity\": 150, \"Light\": -5, \"HumidityRatio\": 0.004}"
```

**Recorded answers:**

```text
GET /health
-> 200 {"model_loaded": true, "status": "healthy"}

POST /predict  (real occupied reading)
-> 200 {"prediction": 1, "probability_occupied": 0.991, "status": "Occupied",
        "recommendation": "The room appears to be occupied. Normal comfort and lighting settings may be maintained."}

POST /predict  (real empty reading)
-> 200 {"prediction": 0, "probability_occupied": 0.0016, "status": "Unoccupied",
        "recommendation": "The room appears to be empty. Consider switching off unnecessary lighting and adjusting AC settings."}

POST /predict  (dark room with high CO2)
-> 200 {"prediction": 0, "probability_occupied": 0.0038, "status": "Unoccupied", "recommendation": "The room appears to be empty. ..."}

POST /predict  (invalid values)
-> 400 {"error": "Some sensor values are missing or invalid.",
        "fields": {"CO2": "This value is required.", "Humidity": "Must be between 0 and 100.",
                   "Light": "Must be between 0 and 5000.", "Temperature": "Must be a number."}}
```

### Batch prediction (many houses at once)

The **Batch** page predicts occupancy for many houses or rooms in one go. Upload a `.csv` or `.xlsx` file
(up to 5 MB and 10,000 rows) with one row per house and the five columns `Temperature`, `Humidity`, `Light`, `CO2`
and `HumidityRatio`. Click **Download template** on the page for an example file.

- Column names are matched loosely (`humidity ratio` or `co2` also work), and other columns, such as a house name, are kept.
- Every row is checked by `DataValidator`, and all valid rows are predicted in one call to the loaded model (`OccupancyPredictor.predict_table()`).
- A row with a missing or impossible value is marked "Not predicted" with the reason; the other rows are still predicted.
- The page shows a summary and the first 200 rows. **Download all results (CSV)** gives every row with `Prediction`, `Status`, `Probability occupied`, `Recommendation` and `Error`.
- The uploaded file is read in memory and never saved on the server.

---

## 7. Retrain the model (notebook)

**This step is optional.** The trained model is already in `models/final_model.pkl`. Retrain only if you want to
reproduce or change it. It needs Option B (Python) set up first.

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

**In VS Code or Jupyter:** open the notebook, choose the `myenv` Python as the kernel, and click **Run All**.

**From the command line** (with `myenv` activated):

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace exploratory_analysis.ipynb
cd ..
```

After retraining, restart `python run.py`, or build the Docker image again, so the app loads the new model.

---

## 8. Run the tests

With Option B set up and `myenv` activated, from the `analytics_project` folder:

```bash
python -m pytest -v
```

`tests/test_pipeline.py` has 28 tests. They cover valid input, missing values, invalid numbers, the `clean_dataset()`
function, the evaluation (baseline F1 = 0, best-model selection), saving and loading the model, the `OccupancyPredictor`
class (output format, real occupied/empty rows, missing model file), every Flask route and batch uploads (CSV, Excel,
bad rows, missing columns), including a check that the API's answers match predictions made directly with `final_model.pkl`.
Last run: **28 passed**.

---

## 9. Project structure

```text
analytics_project/
|-- app/                            the Flask website
|   |-- main.py                     routes: pages, JSON API, batch upload, health check
|   |-- templates/                  HTML pages (Bootstrap 5): base, index, predict, batch
|   `-- static/                     css/style.css, js/main.js, img/, batch_template.csv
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
|-- data/
|   |-- raw/                        original UCI files (never modified)
|   `-- processed/                  cleaned train/val/test CSV files
|-- notebooks/
|   `-- exploratory_analysis.ipynb  the only notebook: EDA -> preprocessing -> tuning -> evaluation -> saves the model
|-- tests/
|   `-- test_pipeline.py            pytest tests
|-- requirements.txt                every package (notebook, tests and website), exact versions
|-- requirements-docker.txt         only the packages the website needs (used by the Dockerfile)
|-- Dockerfile                      recipe for the Docker image (section 4)
|-- .dockerignore                   files kept out of the Docker image
|-- .gitignore                      files kept out of Git (virtual environment, caches)
|-- run.py                          start the website without Docker (section 5)
`-- README.md
```

---

## 10. Classes and modules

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

---

## 11. Dataset

- **Source:** [UCI Occupancy Detection Dataset](https://archive.ics.uci.edu/dataset/357/occupancy-detection) (Candanedo & Feldheim, 2016), CC BY 4.0
- One reading per minute, February 2015, three files (already included in `data/raw/`):

| File | Role | Period | Rows | Occupied |
|---|---|---|---|---|
| `datatraining.txt` | Training + cross-validation | 4–10 Feb | 8,143 | 21.2% |
| `datatest.txt` | Validation (compare tuned models) | 2–4 Feb | 2,665 | 36.5% |
| `datatest2.txt` | Final test (used once) | 11–18 Feb | 9,752 | 21.0% |

**Features (in this order):** `Temperature` (°C), `Humidity` (%), `Light` (lux), `CO2` (ppm), `HumidityRatio` (kg/kg)
**Target:** `Occupancy` (0 = Unoccupied, 1 = Occupied)

---

## 12. Method and results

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

---

## 13. Troubleshooting

### Cloning

| Problem | Fix |
|---|---|
| `git: command not found` / `'git' is not recognized` | Install [Git](https://git-scm.com/downloads) and open a new terminal, or use **Download ZIP** (section 3). |
| `Repository not found` or a sign-in prompt | The repository may be private. Ask the owner to add you as a collaborator, then sign in with your GitHub account. |
| `fatal: destination path 'analytics_project' already exists` | You already cloned it. `cd analytics_project` and run `git pull` instead, or clone into another folder. |

### Docker (Option A)

| Problem | Fix |
|---|---|
| `docker: command not found`, or `Cannot connect to the Docker daemon` | Docker Desktop is not installed or not running. Start it, wait until it says *Engine running*, and open a new terminal. |
| Docker Desktop shows an error about **WSL** (Windows) | Open PowerShell **as Administrator**, run `wsl --install`, restart the computer and open Docker Desktop again. |
| `failed to read dockerfile` / `no such file or directory` during build | You are not in the project folder. `cd` into `analytics_project` (the folder with the `Dockerfile`) and build again. |
| `port is already allocated`, or the page does not open | Something else is using port 5000 (on macOS, often AirPlay Receiver). Use another port: `docker run -d --name smart-home-app -p 5001:5000 smart-home-occupancy`, then open http://localhost:5001 |
| `The container name "/smart-home-app" is already in use` | Remove the old container with `docker rm -f smart-home-app`, then run it again. |
| `/health` shows `"model_loaded": false` | Run `docker logs smart-home-app`. Make sure `models/final_model.pkl` existed when you built the image, then build again. |
| You changed the code or the model, but nothing changed | The image is a snapshot. Build again, remove the old container and run a new one (section 4). |
| `docker logs` in PowerShell shows red `NativeCommandError` text | This is not an error. Gunicorn writes its log to *stderr*, and Windows PowerShell 5 shows that in red. Read the log lines themselves. |

### Python (Option B)

| Problem | Fix |
|---|---|
| `python: command not found` / `'python' is not recognized` | Install Python 3.11 and tick **Add python.exe to PATH**. On macOS/Linux use `python3`. On Windows you can also use `py -3.11`. |
| PowerShell: `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, answer **Y**, then activate again. Or use Command Prompt and `myenv\Scripts\activate.bat`. |
| `pip install` fails with `No matching distribution found` (e.g. for numpy or scikit-learn) | Your Python is older than 3.11. Check with `python --version`, install 3.11, delete `myenv` and create it again. |
| `ModuleNotFoundError: No module named 'flask'` (or another package) | The virtual environment is not active. Activate it (the prompt should start with `(myenv)`) and run `pip install -r requirements.txt`. |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the `analytics_project` folder, not from inside `app/` or `src/`. |
| The terminal says the model could not be loaded, or `/health` shows `"model_loaded": false` | Check that `models/final_model.pkl` exists and that `scikit-learn==1.9.1` is installed (`pip show scikit-learn`). If not, reinstall from `requirements.txt` or retrain the model (section 7). |
| `Address already in use` on port 8000 | Another program uses port 8000. Stop it, or change `port=8000` in `run.py`. |

### Both options

| Problem | Fix |
|---|---|
| The page has no styling or photos | Your browser could not reach the internet (Bootstrap, icons, font and photos load from CDNs). Check the connection. |
| Excel upload says the file could not be read | Save the file as `.xlsx` (not `.xls`), or save it as `.csv`. |
| The live website takes a long time to open | Render's free plan puts the server to sleep when nobody uses it. Wait up to a minute for the first page; later pages are fast. |

---

## References

1. Candanedo, L. (2016). *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N
2. Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. *Energy and Buildings, 112*, 28–39.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR, 12*, 2825–2830.
