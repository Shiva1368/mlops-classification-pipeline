# MLOps Classification Pipeline

[![CI](https://github.com/Shiva1368/mlops-classification-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Shiva1368/mlops-classification-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end, reproducible machine-learning classification workflow built to demonstrate practical MLOps foundations: deterministic data splitting, model training, artifact persistence, evaluation, automated tests, containerization, and continuous integration.

## Project overview

The pipeline trains a Random Forest classifier on scikit-learn's built-in Breast Cancer Wisconsin dataset. It persists the trained model and run metadata, then evaluates the model on the same deterministic hold-out split and writes machine-readable metrics.

**Engineering practices demonstrated**
- Reproducible train/test split with stratification and a fixed random seed.
- Explicit model configuration and class weighting.
- Version-controlled source, dependency manifests, and tooling configuration.
- Automated integration tests for model and metrics artifacts.
- GitHub Actions CI across Python 3.10, 3.11, and 3.12.
- Docker image build as a separate CI job.
- Minimal runtime image and build-context exclusions.

## Architecture

```text
             +----------------------+
             | scikit-learn dataset |
             +----------+-----------+
                        |
                        v
             +----------------------+
             | Stratified split     |
             | 80% train / 20% test |
             +----------+-----------+
                        |
                        v
             +----------------------+
             | Random Forest        |
             | training             |
             +----------+-----------+
                        |
             +----------+-----------+
             |                      |
             v                      v
     model.joblib             metadata.json
             |
             v
     +----------------------+
     | Evaluation on held-  |
     | out test partition   |
     +----------+-----------+
                |
                v
           metrics.json
```

## Repository structure

```text
.
├── .github/workflows/ci.yml  # Test matrix, lint, Docker build
├── src/
│   ├── __init__.py
│   ├── train.py              # Train and persist model + metadata
│   └── evaluate.py           # Evaluate model and write metrics
├── tests/
│   └── test_pipeline.py      # End-to-end artifact and metric tests
├── .dockerignore
├── .gitignore
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Quickstart

### 1. Create an environment

Python 3.10 or newer is required.

```bash
python -m venv .venv
```

Activate it:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 3. Train the model

```bash
python -m src.train
```

Expected artifacts:
- `artifacts/model.joblib` — serialized fitted estimator.
- `artifacts/metadata.json` — dataset, feature, split, and model metadata.

### 4. Evaluate the model

```bash
python -m src.evaluate
```

The evaluation step writes `artifacts/metrics.json` with accuracy, precision, recall, F1 score, and test sample count.

### 5. Run tests and lint

```bash
pytest
ruff check .
```

Or use Make targets where Make is installed:

```bash
make install
make train
make evaluate
make test
make lint
```

## Docker

Build the image:

```bash
docker build -t mlops-classification-pipeline:local .
```

Run training in a container and persist generated artifacts on the host:

```bash
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" mlops-classification-pipeline:local
```

The default container command runs model training. Evaluation can be invoked with:

```bash
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" --entrypoint python mlops-classification-pipeline:local -m src.evaluate
```

## Continuous integration

The GitHub Actions workflow runs on pushes and pull requests targeting `main`, and supports manual dispatch.

| Job | Responsibility |
|---|---|
| Test matrix | Installs dependencies, runs Ruff, and executes pytest on Python 3.10, 3.11, and 3.12 |
| Docker build | Builds the application image to validate the Dockerfile and runtime dependency installation |

The workflow uses read-only repository contents permission and cancels superseded runs for the same ref.

## Model evaluation

Metrics are computed on a stratified 20% hold-out partition. The split is deterministic (`random_state=42`) so training and evaluation reproduce the same test set. Precision, recall, and F1 use scikit-learn's binary classification defaults for the dataset's positive class; the metric output is intended for demonstration, not clinical interpretation.

## Limitations and next steps

This is a compact demonstration project, not a production model-serving system. Potential extensions include:

- Data and model versioning with DVC or an artifact registry.
- Experiment tracking with MLflow.
- Data validation and schema checks.
- Model quality gates and configurable thresholds in CI.
- Container image publishing and deployment automation.
- Prediction API, monitoring, and drift detection.
- SBOM generation, dependency scanning, and image vulnerability scanning.

## Responsible use

The dataset contains medical diagnostic features. This repository is strictly an educational software-engineering and MLOps demonstration. It is **not** validated for clinical use, does not provide medical advice, and must never be used to diagnose, screen, or guide treatment decisions.

## License

Distributed under the MIT License. See [LICENSE](LICENSE).
