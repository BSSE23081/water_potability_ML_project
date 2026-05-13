"""
Water Potability Classifier — FastAPI Backend
ITU ML Lab Project Spring 2026
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
import joblib
import numpy as np
import json
import os
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load artifacts
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

try:
    model = joblib.load(os.path.join(ARTIFACT_DIR, "model.pkl"))
    preprocessor = joblib.load(os.path.join(ARTIFACT_DIR, "preprocessor.pkl"))
    with open(os.path.join(ARTIFACT_DIR, "features.json")) as f:
        meta = json.load(f)
    FEATURES = meta["features"]
    MODEL_NAME = meta["best_model"]
    logger.info(f"Model loaded: {MODEL_NAME}")
except FileNotFoundError as e:
    logger.error(f"Artifact not found: {e}")
    raise

# FastAPI app
app = FastAPI(
    title="Water Potability Classifier API",
    description="Predict whether a water sample is safe to drink based on 9 chemical features.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static UI
UI_DIR = os.path.join(os.path.dirname(__file__), "ui")
if os.path.exists(UI_DIR):
    app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")


# Schemas
class WaterSample(BaseModel):
    ph:                float = Field(..., ge=0.0, le=14.0,   description="pH value (0-14)", example=7.2)
    Hardness:          float = Field(..., ge=0.0, le=1000.0, description="Water hardness (mg/L)", example=204.89)
    Solids:            float = Field(..., ge=0.0,            description="Total dissolved solids (ppm)", example=20791.32)
    Chloramines:       float = Field(..., ge=0.0, le=15.0,   description="Chloramines (ppm)", example=7.3)
    Sulfate:           float = Field(..., ge=0.0, le=500.0,  description="Sulfate (mg/L)", example=368.5)
    Conductivity:      float = Field(..., ge=0.0, le=800.0,  description="Electrical conductivity (μS/cm)", example=564.3)
    Organic_carbon:    float = Field(..., ge=0.0, le=30.0,   description="Organic carbon (ppm)", example=10.38)
    Trihalomethanes:   float = Field(..., ge=0.0, le=130.0,  description="Trihalomethanes (μg/L)", example=86.99)
    Turbidity:         float = Field(..., ge=0.0, le=10.0,   description="Water turbidity (NTU)", example=2.96)


class PredictionResponse(BaseModel):
    potable: bool
    label: str
    confidence: float
    risk_level: str
    model_used: str
    feature_values: dict


# Helper function to convert probability to risk level
def risk_level(prob: float) -> str:
    if prob >= 0.75:
        return "Safe"
    elif prob >= 0.50:
        return "Likely Safe"
    elif prob >= 0.30:
        return "Likely Unsafe"
    else:
        return "Unsafe"


# Endpoints
@app.get("/", include_in_schema=False)
def root():
    return FileResponse(os.path.join(UI_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/predict", response_model=PredictionResponse)
def predict(sample: WaterSample):

    try:
        values = [getattr(sample, feat) for feat in FEATURES]
        X = np.array(values).reshape(1, -1)

        X_proc = preprocessor.transform(X)

        pred  = int(model.predict(X_proc)[0])
        prob  = float(model.predict_proba(X_proc)[0][1])

        return PredictionResponse(
            potable=bool(pred),
            label="Potable (Safe)" if pred == 1 else "Not Potable (Unsafe)",
            confidence=round(prob, 4),
            risk_level=risk_level(prob),
            model_used=MODEL_NAME,
            feature_values={feat: val for feat, val in zip(FEATURES, values)},
        )
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info")
def model_info():
    return {
        "model_name": MODEL_NAME,
        "features": FEATURES,
        "feature_count": len(FEATURES),
        "classes": {0: "Not Potable", 1: "Potable"},
        "preprocessing": "Median imputation + Standard scaling + SMOTE (training only)",
    }


@app.get("/sample-input")
def sample_input():
    return {
        "ph": 7.08,
        "Hardness": 204.89,
        "Solids": 20791.32,
        "Chloramines": 7.30,
        "Sulfate": 368.52,
        "Conductivity": 564.31,
        "Organic_carbon": 10.38,
        "Trihalomethanes": 86.99,
        "Turbidity": 2.96
    }
