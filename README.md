# MLOps Classification Pipeline

[![CI](https://github.com/Shiva1368/mlops-classification-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Shiva1368/mlops-classification-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A reproducible machine-learning classification pipeline that demonstrates practical MLOps foundations: data splitting, model training, artifact persistence, evaluation, automated testing, linting, containerization, and continuous integration.

> **Project type:** Educational portfolio project  
> **Primary stack:** Python, scikit-learn, pytest, Ruff, Docker, GitHub Actions

## Overview

This project trains a Random Forest classifier using scikit-learn's built-in Breast Cancer Wisconsin dataset. The workflow saves the trained estimator and run metadata, then evaluates the model on the same deterministic hold-out partition and writes machine-readable metrics.

The repository focuses on the engineering practices around a machine-learning workflow—not only on fitting a model.

### What this project demonstrates

- Reproducible, stratified train/test splitting with a fixed random seed.
- Training and persistence of a scikit-learn estimator.
- Separate training and evaluation entry points.
- Machine-readable model metadata and evaluation metrics.
- Automated integration tests with pytest.
- Static linting with Ruff.
- Continuous integration on Python 3.10, 3.11, and 3.12.
- Docker image build validation in CI.

## Pipeline architecture

```mermaid
flowchart TD
    A[scikit-learn Breast Cancer dataset] --> B[Stratified train/test split]
    B --> C[Train Random Forest]
    C --> D[Save model.joblib]
    C --> E[Save metadata.json]
    D --> F[Evaluate on hold-out test set]
    F --> G[Save metrics.json]
```

The split is configured as 80% training data and 20% test data, with a fixed random state to make the training and evaluation steps consistent.

## Repository structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml          # Lint, test matrix, and Docker build
├── src/
│   ├── __init__.py
│   ├── train.py            # Train model and save model + metadata
│   └── evaluate.py         # Load model and write evaluation metrics
├── tests/
│   └── test_pipeline.py    # Integration tests for generated artifacts
├── .dockerignore
├── .gitignore
├── Dockerfile
├── LICENSE
├── Makefile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Getting started

### Requirements

- Python 3.10 or newer
- Git (to clone the repository)
- Docker Desktop (optional; only needed for container execution)

### 1. Clone the repository

```bash
git clone https://github.com/Shiva1368/mlops-classification-pipeline.git
cd mlops-classification-pipeline
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use this command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 4. Train the model

```bash
python -m src.train
```

The training step creates an `artifacts/` directory containing:

| File | Description |
|---|---|
| `model.joblib` | Serialized trained Random Forest estimator |
| `metadata.json` | Dataset, feature, split, and model metadata |

### 5. Evaluate the model

Run evaluation after training:

```bash
python -m src.evaluate
```

This creates `artifacts/metrics.json`, which contains the evaluation metrics (including accuracy, precision, recall, F1 score, and test sample count).

### 6. Run code quality checks and tests

```bash
ruff check .
pytest
```

You can also use the Makefile targets if GNU Make is installed:

```bash
make install
make train
make evaluate
make lint
make test
```

## Docker

Build the image:

```bash
docker build -t mlops-classification-pipeline:local .
```

Run training and persist artifacts in the project directory.

**macOS / Linux**

```bash
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" mlops-classification-pipeline:local
```

**Windows PowerShell**

```powershell
docker run --rm -v "${PWD}/artifacts:/app/artifacts" mlops-classification-pipeline:local
```

To run evaluation in the container after training:

```bash
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" --entrypoint python mlops-classification-pipeline:local -m src.evaluate
```

## Continuous integration

GitHub Actions runs automatically on pushes and pull requests targeting `main`. It can also be started manually with the workflow dispatch option.

| CI job | Checks |
|---|---|
| Test matrix | Installs dependencies, runs Ruff, and executes pytest on Python 3.10, 3.11, and 3.12 |
| Docker build | Builds the Docker image to validate the Dockerfile and runtime dependency installation |

The workflow requests read-only repository contents permission and cancels superseded runs for the same branch or pull request.

**Latest verified CI run:** [View GitHub Actions results](https://github.com/Shiva1368/mlops-classification-pipeline/actions/runs/46142304698) — all four jobs completed successfully (three Python test jobs and one Docker build job).

## Evaluation notes

Evaluation uses a stratified 20% hold-out partition. A fixed `random_state=42` keeps the split reproducible between training and evaluation.

The metrics are intended to demonstrate a standard machine-learning evaluation workflow. They are not evidence of clinical performance, and they should not be interpreted as medical guidance. See [Responsible use](#responsible-use).

## Current scope and possible extensions

This repository is a compact MLOps foundation project. It does not currently claim to be a production deployment platform or a hosted prediction service.

Potential next improvements:

- Add a prediction API with FastAPI and request validation.
- Add API and edge-case tests, plus test coverage reporting.
- Track experiments and model parameters with MLflow.
- Add data validation and model-quality thresholds to CI.
- Add dependency and container vulnerability scanning.
- Add model versioning and deployment automation.

## Responsible use

The dataset includes medical diagnostic features. This repository is strictly an educational software-engineering and MLOps demonstration. The model is **not validated for clinical use** and must never be used to diagnose, screen, or guide treatment decisions.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).
