import os
import mlflow
from fastapi import FastAPI, HTTPException
from mlflow.catboost import load_model
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi import FastAPI
from mlflow.catboost import load_model
from pydantic import BaseModel
from pathlib import Path
import json
load_dotenv()
import xgboost as xgb
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

BOOSTER_PATH = BASE_DIR / "xgb_booster.json"
FEATURE_ORDER_PATH = BASE_DIR / "xgb_feature_order.json"

MLFLOW_EXPERIMENT_NAME = "fraud_detection_baseline_xgboost"
MLFLOW_TRACKING_URI = "https://dagshub.com/gyawaliadarsh/Fraud-Detection-From_Scratch.mlflow"
MLFLOW_TRACKING_USERNAME = os.getenv("MLFLOW_TRACKING_USERNAME")
MLFLOW_TRACKING_PASSWORD = os.getenv("MLFLOW_TRACKING_PASSWORD")
MODEL_URI = os.getenv("MODEL_URI")

app = FastAPI(title="Fraud Detection API")

model = None
booster = None
feature_order = None

@app.on_event("startup")
def load_ml_model():
    global model
    os.environ["MLFLOW_TRACKING_USERNAME"] = MLFLOW_TRACKING_USERNAME
    os.environ["MLFLOW_TRACKING_PASSWORD"] = MLFLOW_TRACKING_PASSWORD
    if not MODEL_URI:
        raise ValueError("MODEL_URI environment variable is not set")

    with open(FEATURE_ORDER_PATH, "r") as f:
        feature_order = json.load(f)

    booster = xgb.Booster()
    booster.load_model(str(BOOSTER_PATH))


    print("XGBoost booster loaded")
    print(f"Number of expected features: {len(feature_order)}")



@app.get("/")
def root():
    return {"status": "Fraud Detection API is running"}

@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "model_loaded": model is not None,
        "model_uri": MODEL_URI
        }




class PredictionResponse(BaseModel):
    prediction: int
    fraud_probability: float
    decision: str


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: dict):
    if booster is None or feature_order is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # 1. Schema validation: required columns
    missing_cols = [
        col for col in feature_order
        if col not in payload
    ]

    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "schema_validation_failed",
                "reason": "missing_required_columns",
                "missing_columns": missing_cols,
                "num_missing": len(missing_cols),
            },
        )

    # 2. Optional: reject extra columns
    extra_cols = [
        col for col in payload.keys()
        if col not in feature_order
    ]

    if extra_cols:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "schema_validation_failed",
                "reason": "extra_unknown_columns",
                "extra_columns": extra_cols,
                "num_extra": len(extra_cols),
            },
        )

    # 3. Type validation + casting
    row = []

    for col in feature_order:
        value = payload.get(col)

        try:
            if value is None:
                row.append(np.nan)
            else:
                row.append(float(value))
        except Exception:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "schema_validation_failed",
                    "reason": "invalid_type",
                    "column": col,
                    "received_value": value,
                    "expected_type": "numeric/float",
                },
            )
    # Predictions

    X = np.array([row],dtype=float)
    dmatrix = xgb.DMatrix(X,feature_name=feature_order)

    print("This is Dmatrix data structure for spark xgboost ")
    print(dmatrix)

    probability = float(booster.predict(dmatrix)[0])

    threshold = 0.5

    prediction = int(probability >= threshold)



    return PredictionResponse(
        fraud_probability=probability,
        prediction=prediction,
        decision="fraud" if prediction == 1 else "not_fraud",
    )

