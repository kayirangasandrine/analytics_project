"""
Start the website:

    python run.py

Then open http://127.0.0.1:8000 in a browser.

Retrain and save the model (models/final_model.pkl):

    python run.py train
"""
import sys


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        from src.pipeline import run_training
        run_training()
    else:
        from app.main import app
        app.run(host="127.0.0.1", port=8000, debug=False)


if __name__ == "__main__":
    main()
