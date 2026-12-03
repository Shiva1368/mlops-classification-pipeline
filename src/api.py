"""FastAPI inference service for the trained classification model."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_ARTIFACTS_DIR = Path("artifacts")


class PredictionRequest(BaseModel):
    """A single observation containing the model's numeric input features."""

    model_config = ConfigDict(extra="forbid")

    features: list[float] = Field(
        ..., min_length=1, description="Numeric feature values in training-dataset order."
    )

    @field_validator("features")
    @classmethod
    def features_must_be_finite(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(value) for value in values):
            raise ValueError("All feature values must be finite numbers.")
        return values


def create_app(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> FastAPI:
    """Create an API instance using model artifacts from the given directory."""
    app = FastAPI(
        title="MLOps Classification API",
        description=(
            "Inference API for the educational Breast Cancer Wisconsin "
            "Random Forest classification pipeline."
        ),
        version="1.0.0",
    )
    app.state.artifacts_dir = Path(artifacts_dir)
    app.state.model = None
    app.state.metadata = None

    def load_artifacts() -> tuple[Any, dict[str, Any]]:
        if app.state.model is not None and app.state.metadata is not None:
            return app.state.model, app.state.metadata

        model_path = app.state.artifacts_dir / "model.joblib"
        metadata_path = app.state.artifacts_dir / "metadata.json"
        if not model_path.is_file() or not metadata_path.is_file():
            raise HTTPException(
                status_code=503,
                detail="Model artifacts are unavailable. Run python -m src.train first.",
            )

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model = joblib.load(model_path)
            feature_names = metadata["feature_names"]
            target_names = metadata["target_names"]
            if not isinstance(feature_names, list) or not isinstance(target_names, list):
                raise ValueError("Invalid feature or target metadata.")
            if len(feature_names) != int(model.n_features_in_):
                raise ValueError("Metadata feature count does not match the model.")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=503, detail="Model artifacts are invalid or cannot be loaded."
            ) from exc

        app.state.model = model
        app.state.metadata = metadata
        return model, metadata

    @app.get("/health", tags=["Operations"])
    def health() -> dict[str, Any]:
        try:
            load_artifacts()
        except HTTPException:
            return {"status": "degraded", "model_loaded": False}
        return {"status": "ok", "model_loaded": True}

    @app.get("/model-info", tags=["Model"])
    def model_info() -> dict[str, Any]:
        _, metadata = load_artifacts()
        return {
            "model_type": metadata["model_type"],
            "dataset": metadata["dataset"],
            "feature_count": len(metadata["feature_names"]),
            "feature_names": metadata["feature_names"],
            "target_names": metadata["target_names"],
        }

    @app.post("/predict", tags=["Model"])
    def predict(request: PredictionRequest) -> dict[str, Any]:
        model, metadata = load_artifacts()
        expected_count = len(metadata["feature_names"])
        if len(request.features) != expected_count:
            raise HTTPException(
                status_code=422,
                detail=f"Expected {expected_count} features; received {len(request.features)}.",
            )

        try:
            predicted_class = int(model.predict([request.features])[0])
            probabilities = model.predict_proba([request.features])[0]
        except (ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=422, detail="The supplied features could not be processed."
            ) from exc

        target_names = metadata["target_names"]
        if predicted_class < 0 or predicted_class >= len(target_names):
            raise HTTPException(status_code=500, detail="Model returned an unknown class.")

        return {
            "predicted_class": predicted_class,
            "predicted_label": target_names[predicted_class],
            "probabilities": {
                target_names[index]: float(probability)
                for index, probability in enumerate(probabilities)
            },
        }

    return app


app = create_app()
