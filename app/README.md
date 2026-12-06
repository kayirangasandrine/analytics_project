# SmartSolar Home – Occupancy Detection Web App

A Flask website that uses the trained machine learning model from
`notebook/Model_training.ipynb` to predict whether a room is **Occupied** or **Unoccupied**
from five sensor readings: Temperature, Humidity, Light, CO2 and HumidityRatio.

## Project structure

```text
analytics_project/
├── models/
│   ├── best_occupancy_model.joblib   <- created by the notebook (scaler + model in one Pipeline)
│   └── best_model_info.json          <- model name, feature order, test scores
├── notebook/
│   └── Model_training.ipynb          <- trains and saves the model
└── app/
    ├── app.py                        <- Flask backend (routes + model loading)
    ├── requirements.txt
    ├── README.md
    ├── templates/
    │   ├── base.html                 <- shared layout: navbar, footer, CSS/JS links
    │   ├── index.html                <- Home page
    │   └── predict.html              <- Predict page (form + result)
    └── static/
        ├── css/style.css             <- custom styles on top of Bootstrap 5
        └── js/main.js                <- sends the form to /api/predict and shows the result
```

## How the parts connect

1. **Home page (`/`)**: `app.py` renders `index.html`. The "Our model" scores are read from
   `models/best_model_info.json`, so they always match the notebook's results.
2. **Predict page (`/predict`)**: shows the form in `predict.html`.
3. **JavaScript (`main.js`)**: when you click **Predict Occupancy**, it checks the inputs and sends them as
   JSON to `/api/predict`. The result appears without reloading the page.
4. **ML API (`/api/predict`)**: `app.py` validates the values, puts them in a one-row DataFrame
   in the training column order, and calls `model.predict()`. It returns JSON such as
   `{"prediction": 1, "label": "Occupied", "confidence": 0.95, ...}`.
5. **Model**: `best_occupancy_model.joblib` is a scikit-learn **Pipeline**: the `StandardScaler`
   fitted on the training data, followed by the Logistic Regression model. Scaling happens
   inside the pipeline, so **there is no separate `scaler.pkl`**.
6. **Without JavaScript**: the form also does a normal POST to `/predict`, and the server
   renders the result in the same page.

## Run it locally

From the `analytics_project` folder:

```bash
# 1. Create and activate a virtual environment (skip if myenv already exists)
python -m venv myenv
myenv\Scripts\activate            # Windows
# source myenv/bin/activate       # macOS / Linux

# 2. Install the requirements
pip install -r app/requirements.txt

# 3. Make sure the model exists (run the notebook once if models/ is empty)

# 4. Start the app
cd app
python app.py
```

Then open **http://127.0.0.1:8000** in your browser.

## API example

Interactive docs: open **http://127.0.0.1:8000/docs** (Swagger UI). Choose an endpoint, then click **Try it out** and **Execute**.

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
     -H "Content-Type: application/json" \
     -d "{\"Temperature\": 21.6, \"Humidity\": 24.39, \"Light\": 473, \"CO2\": 812, \"HumidityRatio\": 0.003888}"
```

| Status | Meaning |
|---|---|
| 200 | Prediction returned |
| 400 | Missing or invalid values (the `fields` key says which ones) |
| 503 | The model file is not available on the server |
| 500 | Unexpected server error |

## Replacing the images

All image links are at the **top of `templates/index.html`**:

```jinja
{% set hero_image   = "https://images.unsplash.com/..." %}  {# modern house #}
{% set roof_image   = "..." %}                              {# solar panels on a roof #}
{% set solar_image  = "..." %}                              {# solar / grid power #}
{% set family_image = "..." %}                              {# happy family at home #}
{% set sensor_image = "..." %}                              {# bright modern home #}
```

To use your own image, put it in `app/static/img/` and change the line to, for example:
`{% set hero_image = url_for('static', filename='img/house.jpg') %}`

The current photos are from Unsplash (free to use under the Unsplash License).

## Troubleshooting

| Problem | Fix |
|---|---|
| Yellow warning "model file was not found" or API returns 503 | Run `notebook/Model_training.ipynb` from top to bottom. It creates `models/best_occupancy_model.joblib`. Then restart `python app.py`. |
| Model fails to load / warning about versions | The model must be loaded with the same scikit-learn version that trained it (1.9.1). Run `pip install scikit-learn==1.9.1`, or re-run the notebook with your installed version. |
| `ModuleNotFoundError: No module named 'flask'` (or pandas, sklearn) | The virtual environment is not active, or the requirements are not installed. Activate `myenv` and run `pip install -r app/requirements.txt`. |
| `TemplateNotFound: index.html` | The `templates/` folder must be next to `app.py`, with the exact names `base.html`, `index.html` and `predict.html`. |
| Page has no styling or icons | Bootstrap, the icons and the font load from the internet (CDN). Check your connection. |
| "Could not reach the server" on the Predict page | The Flask app stopped. Start it again with `python app.py`. |
| Port 8000 already in use | Change the last line of `run.py` to use another port, e.g. `port=8001`. |

## Note

The model was trained on sensor data from an **office room** (UCI Occupancy Detection Dataset, 2015).
This website is a student demonstration of how occupancy predictions could support smart-home
energy decisions. It does not measure real electricity savings and is not a certified control system.
