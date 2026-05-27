import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any
import sys
sys.path.append("/opt/spark/work-dir")

from ETL.configs.configs import MLFLOW_TRACKING_URI, MLFLOW_MODEL_URI


app = FastAPI(
    title="Fraud Detection API",
    version="0.1.0"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

model = mlflow.pyfunc.load_model(MLFLOW_MODEL_URI)


class PredictionRequest(BaseModel):
    features: Dict[str, Any]


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict")
def predict(request: PredictionRequest):
    input_df = pd.DataFrame([request.features])

    fraud_probability = model.predict(input_df)[0]

    decision = "fraud" if fraud_probability >= 0.5 else "not_fraud"

    return {
        "fraud_probability": float(fraud_probability),
        "decision": decision
    }