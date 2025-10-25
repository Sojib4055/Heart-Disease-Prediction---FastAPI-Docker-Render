# Heart Disease Prediction - FastAPI + Docker + Render

Machine-learning powered API that predicts the likelihood of heart disease using the classic Kaggle dataset. The project walks through model training, serving with FastAPI, containerizing with Docker, and deploying to Render.

## Project Highlights
- Trains a `HistGradientBoostingClassifier` on the Kaggle heart disease dataset and records key metrics.
- Serves predictions through a FastAPI service with documented REST endpoints.
- Dockerized with a health check so the container is production ready.
- Render deployment ready; the same image runs locally and in the cloud.

## Repository Layout
- `scripts/train.py` - end-to-end training pipeline (feature prep, model fit, metrics export).
- `model/heart_model.joblib` - persisted scikit-learn model used for inference.
- `model/metadata.json` - captures model name, sklearn version, and evaluation metrics.
- `app/main.py` - FastAPI app exposing `/health`, `/info`, `/predict`.
- `app/schemas.py` - Pydantic schemas for request/response payloads.
- `Dockerfile`, `docker-compose.yml` - build and runtime configuration for Docker.
- `requirements.txt` - Python dependencies.

## Prerequisites
- Python 3.11+
- Docker Desktop (with Compose v2)
- Kaggle dataset download (see training section)

## 1. Dataset and Training
1. Download https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset and place `heart.csv` under `data/`.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1  # PowerShell on Windows
   pip install -r requirements.txt
   ```
3. Train and export the model:
   ```bash
   python scripts/train.py
   ```
   The script drops rows with missing values, fits `HistGradientBoostingClassifier`, evaluates accuracy (0.985), AUC (0.992), F1 (0.986), and writes artifacts to `model/`.

## 2. Running the API Locally
1. Activate the virtual environment.
2. Launch Uvicorn:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
3. Explore the interactive docs at http://127.0.0.1:8000/docs.
4. Sample `POST /predict` payload:
   ```json
   {
     "age": 57,
     "sex": 1,
     "cp": 0,
     "trestbps": 130,
     "chol": 260,
     "fbs": 0,
     "restecg": 1,
     "thalach": 130,
     "exang": 1,
     "oldpeak": 2.3,
     "slope": 1,
     "ca": 1,
     "thal": 2
   }
   ```

## 3. Containerizing with Docker
1. Build the image:
   ```bash
   docker-compose build
   ```
2. Run the container:
   ```bash
   docker-compose up
   ```
3. Visit http://127.0.0.1:8000/docs to confirm the API works inside Docker.
4. Stop with `Ctrl+C`, or run `docker-compose down` in another terminal.
5. Health check: the compose file uses `curl http://localhost:8000/health` to monitor container status (Dockerfile installs curl).

## 4. Deploying to Render
1. Commit all repo changes (including `model/` artifacts) and push to GitHub.
2. On Render:
   - Click **New > Web Service**.
   - Choose **Docker** environment and connect the GitHub repo.
   - Keep build context and Dockerfile path as `.`.
   - Confirm port `8000` is exposed (Render auto-detects from the Dockerfile CMD).
3. After the build, test the endpoints:
   - `https://<service>.onrender.com/health`
   - `https://<service>.onrender.com/info`
   - `POST https://<service>.onrender.com/predict` using the JSON payload above.

## Troubleshooting Tips
- **Health check failing**: ensure `docker-compose build` was run after installing curl, and the API is listening on port 8000.
- **Dataset missing**: double-check `data/heart.csv` exists before training; Render deployments need the artifacts committed to `model/`.
- **Large model changes**: rerun `python scripts/train.py` to refresh metrics and artifacts after tweaking features or algorithms.

## License
Shared for learning and portfolio purposes; feel free to adapt for your own deployments.
