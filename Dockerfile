# Docker image for the Smart Home Occupancy Detection website.
# Build:  docker build -t smart-home-occupancy .
# Run:    docker run --name smart-home-app -p 5000:5000 smart-home-occupancy
# Then open http://localhost:5000

# 1. Start from a small official Python image.
#    Python 3.11 is the version used to train and save models/final_model.pkl.
FROM python:3.11-slim

# 2. Python settings: do not write .pyc files, and print logs straight away (so "docker logs" shows them)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Every following command runs inside the /app folder of the container
WORKDIR /app

# 4. Install the Python packages first.
#    Docker caches this step, so changing the code later does not reinstall everything.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 5. Copy only what the website needs: the Flask app, the shared src code and the trained model.
#    The model is copied, never retrained, inside the container.
COPY app/ ./app/
COPY src/ ./src/
COPY models/ ./models/

# 6. Do not run as the administrator (root) user
RUN useradd --create-home appuser
USER appuser

# 7. The website listens on port 5000 inside the container
EXPOSE 5000

# 8. Docker checks the /health route every 30 seconds and marks the container healthy or unhealthy
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"

# 9. Start the website with Gunicorn, a production web server.
#    "app.main:app" means: the variable called app inside app/main.py.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "60", "app.main:app"]
