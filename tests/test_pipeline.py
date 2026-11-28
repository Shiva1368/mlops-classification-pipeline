"""Integration tests for training and evaluation."""
import json
import joblib
from src.evaluate import evaluate
from src.train import train

def test_training_persists_loadable_model_and_metadata(tmp_path):
    result = train(tmp_path)
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    assert model_path.is_file()
    assert metadata_path.is_file()
    assert joblib.load(model_path).__class__.__name__ == "RandomForestClassifier"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["train_samples"] > metadata["test_samples"]
    assert len(result["X_test"]) == metadata["test_samples"]

def test_evaluation_writes_valid_metrics(tmp_path):
    train(tmp_path)
    metrics = evaluate(tmp_path / "model.joblib", tmp_path)
    metrics_path = tmp_path / "metrics.json"
    assert metrics_path.is_file()
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == metrics
    for name in ("accuracy", "precision", "recall", "f1_score"):
        assert 0.0 <= metrics[name] <= 1.0
    assert metrics["test_samples"] > 0
