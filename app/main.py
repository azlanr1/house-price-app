"""FastAPI service exposing the California house price model."""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import HealthResponse, HouseFeatures, PredictionResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("house-price-api")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
STATIC_DIR = Path(__file__).parent / "static"

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request.
    try:
        bundle = joblib.load(MODEL_PATH)
        state.update(bundle)
        logger.info("Loaded %s model from %s", bundle.get("version"), MODEL_PATH)
    except FileNotFoundError:
        logger.error("Model file not found at %s - run train.py first", MODEL_PATH)
    yield
    state.clear()


app = FastAPI(
    title="California House Price API",
    description="Predicts median house value for a California district.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    loaded = "model" in state
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_version=state.get("version"),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures) -> PredictionResponse:
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    row = pd.DataFrame([features.to_row()], columns=state["features"])
    value = float(state["model"].predict(row)[0]) * 100_000  # target is in $100k units
    return PredictionResponse(predicted_price=round(value, 2), model_version=state["version"])
