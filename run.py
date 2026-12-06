"""
Start the website:

    python run.py

Then open http://127.0.0.1:8000 in a browser.

The app loads models/final_model.pkl, which is created by notebooks/exploratory_analysis.ipynb.
"""
from app.main import app

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
