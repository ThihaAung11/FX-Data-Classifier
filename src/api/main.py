"""Web service for the price-direction model (FastAPI).

The caller sends recent prices to ``/predict``; the server turns them into features (using
the same code as training) and returns the guess (up/down) with a probability.

The model is loaded once on startup (the ``lifespan`` handler) and kept on ``app.state``.

Run:  ``uv run uvicorn src.api.main:app --reload``
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import timedelta

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import PredictRequest, PredictResponse
from src.config import BAR_MINUTES, MODEL_PATH
from src.ml.features import compute_feature_row

logger = logging.getLogger("fx_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the service starts; drop it when it stops."""
    if MODEL_PATH.exists():
        app.state.bundle = joblib.load(MODEL_PATH)
        logger.info("loaded model %s", app.state.bundle.name)
    else:
        app.state.bundle = None
        logger.warning("no model at %s — run training first", MODEL_PATH)
    yield
    app.state.bundle = None


app = FastAPI(
    title="FX Price-Direction Classifier",
    description="Baseline model: does the next 5-minute bar close up?",
    version="0.1.0",
    lifespan=lifespan,
)


def _get_bundle(request: Request):
    """Return the loaded model, or a 503 if it isn't there."""
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="model not loaded; run training first")
    return bundle


@app.get("/health")
def health(request: Request) -> dict:
    """Quick check that the service is up and a model is loaded."""
    bundle = _get_bundle(request)
    return {
        "status": "ok",
        "name": bundle.name,
        "model_name": bundle.model_name,
        "trained_at": bundle.trained_at,
        "feature_columns": bundle.feature_columns,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    """Turn recent prices into features, then guess the next bar's direction."""
    bundle = _get_bundle(request)

    # Same feature code as training -> no train/serve mismatch.
    features = compute_feature_row(req.closes, req.volumes)
    row = pd.DataFrame([[features[col] for col in bundle.feature_columns]],
                       columns=bundle.feature_columns)

    score_up = float(bundle.model.predict_proba(row)[0][1])
    pred = int(score_up >= 0.5)

    # We predict the bar AFTER the latest one we were given.
    latest = req.latest_time()
    predicts_for = latest + timedelta(minutes=BAR_MINUTES) if latest else None

    logger.info("predict latest=%s -> %s (%.3f)", latest, pred, score_up)

    return PredictResponse(
        prediction=pred,
        direction="up" if pred == 1 else "down",
        score_up=score_up,
        predicts_for=predicts_for,
        model_name=bundle.name,
    )
