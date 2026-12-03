# MLOps Classification Pipeline

[![CI](https://github.com/Shiva1368/mlops-classification-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Shiva1368/mlops-classification-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A reproducible machine-learning classification pipeline demonstrating model training, artifact persistence, evaluation, a validated inference API, automated tests, Docker, and continuous integration.

> **Project type:** Educational portfolio project  
> **Primary stack:** Python, scikit-learn, FastAPI, pytest, Ruff, Docker, GitHub Actions

## Overview

The project trains a Random Forest classifier using scikit-learn's built-in Breast Cancer Wisconsin dataset. It saves the estimator and metadata, evaluates the model on a deterministic hold-out partition, and exposes predictions through a FastAPI service.

### What this project demonstrates

- Reproducible, stratified train/test splitting with a fixed random seed.
- Training and persistence of a scikit-learn estimator.
- Machine-readable model metadata and evaluation metrics.
- REST inference endpoints with input validation and error handling.
- Automated pipeline and API tests with pytest.
- Static linting with Ruff.
- Continuous integration on Python 3.10, 3.11, and 3.12.
- Docker image build validation in CI.

## Architecture

```mermaid
flowchart TD
    A[Breast Cancer Wisconsin dataset] --> B[Stratified train/test split]
    B --> C[Train Random Forest]
    C --> D[model.joblib]
    C --> E[metadata.json]
    D --> F[FastAPI inference service]
    E --> F
    F --> G[POST /predict]
    D --> H[Hold-out evaluation]
    H --> I[metrics.json]
```

The split uses 80% training data and 20% test data, with a fixed random state of 42.

## Repository structure

```text
.
├── .github/workflows/ci.yml
├── src/
│   ├── __init__.py
│   ├── api.py              # FastAPI inference service
│   ├── train.py            # Train model and save artifacts
│   └── evaluate.py         # Evaluate saved model
├── tests/
│   ├── test_api.py         # API and validation tests
│   └── test_pipeline.py    # Training/evaluation integration tests
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Getting started

### Requirements

- Python 3.10 or newer
- Git
- Docker Desktop (optional)

### 1. Clone and enter the repository

```powershell
git clone https://github.com/Shiva1368/mlops-classification-pipeline.git
cd mlops-classification-pipeline
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this in the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 4. Train the model and evaluate it

```powershell
python -m src.train
python -m src.evaluate
```

Training creates `artifacts/model.joblib` and `artifacts/metadata.json`. Evaluation writes `artifacts/metrics.json`.

### 5. Start the API

Train the model first, then start the server:

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Reports whether model artifacts are loaded |
| GET | `/model-info` | Returns model, dataset, and feature metadata |
| POST | `/predict` | Validates feature input and returns a prediction with class probabilities |

The prediction request contains a `features` array with exactly 30 numeric values, in the order listed by `GET /model-info`. Non-finite values and requests with extra fields are rejected.

For the request schema and an interactive example, open the Swagger UI at `/docs`; it lists all 30 named features in the required order.

The API returns the predicted class, its label, and class probabilities. Use the Swagger UI at `/docs` to submit a request interactively.

### 6. Run quality checks and tests

```powershell
ruff check .
pytest
```

## Docker

Build the image:

```powershell
docker build -t mlops-classification-pipeline:local .
```

Run the container. It trains the model at startup and then serves the API on port 8000:

```powershell
docker run --rm -p 8000:8000 mlops-classification-pipeline:local
```

Open [http://localhost:8000/docs](http://localhost:8000/docs).

## Continuous integration

GitHub Actions runs on pushes and pull requests targeting `main`.

| CI job | Checks |
|---|---|
| Test matrix | Installs development dependencies, runs Ruff, and executes pytest on Python 3.10, 3.11, and 3.12 |
| Docker build | Builds the Docker image |

## Evaluation notes and responsible use

Evaluation uses a stratified 20% hold-out partition and `random_state=42`. Metrics demonstrate a standard ML evaluation workflow; they are not evidence of clinical performance.

The dataset contains medical diagnostic features. This project is strictly an educational software-engineering and MLOps demonstration. The model is **not validated for clinical use** and must never be used to diagnose, screen, or guide treatment decisions.

## Possible next improvements

- Experiment tracking with MLflow.
- Data validation and model-quality thresholds in CI.
- Dependency and container vulnerability scanning.
- Model versioning and deployment automation.

## License

MIT. See [LICENSE](LICENSE).
