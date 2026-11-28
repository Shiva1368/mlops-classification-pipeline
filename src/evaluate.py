"""Evaluate a persisted classifier and write machine-readable metrics."""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
from typing import Any
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from src.train import RANDOM_STATE, TEST_SIZE

LOGGER = logging.getLogger(__name__)

def evaluate(model_path: Path = Path("artifacts/model.joblib"), output_dir: Path = Path("artifacts")) -> dict[str, Any]:
    """Evaluate the model on the deterministic held-out test split."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Run python -m src.train first.")
    dataset = load_breast_cancer()
    _, X_test, _, y_test = train_test_split(
        dataset.data, dataset.target, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=dataset.target,
    )
    model = joblib.load(model_path)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "test_samples": int(len(y_test)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info("Evaluation metrics: %s", json.dumps(metrics, sort_keys=True))
    LOGGER.info("Metrics saved to %s", metrics_path)
    return metrics

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    evaluate(args.model_path, args.output_dir)

if __name__ == "__main__":
    main()
