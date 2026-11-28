"""Train and persist a reproducible binary classification model."""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
from typing import Any
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42
TEST_SIZE = 0.2

def train(output_dir: Path = Path("artifacts")) -> dict[str, Any]:
    """Train the classifier and save the model plus run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.data, dataset.target, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=dataset.target,
    )
    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    model_path = output_dir / "model.joblib"
    metadata_path = output_dir / "metadata.json"
    joblib.dump(model, model_path)
    metadata = {
        "model_type": "RandomForestClassifier",
        "dataset": "Breast Cancer Wisconsin (scikit-learn built-in)",
        "feature_names": list(dataset.feature_names),
        "target_names": list(dataset.target_names),
        "random_state": RANDOM_STATE, "test_size": TEST_SIZE,
        "train_samples": int(len(y_train)), "test_samples": int(len(y_test)),
        "model_path": str(model_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    LOGGER.info("Model saved to %s", model_path)
    return {"model": model, "X_test": X_test, "y_test": y_test, "metadata": metadata}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train(args.output_dir)

if __name__ == "__main__":
    main()
