"""
app.py
FastAPI serving layer for Customer Churn Prediction (ONNX model)
"""

import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ---------------------------------------------------
# Load model + scaler ONCE at startup (not per request)
# ---------------------------------------------------
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a customer will churn using an ONNX-exported model",
    version="1.0.0"
)

ort_session = ort.InferenceSession("models/saved/churn_model.onnx")
scaler = joblib.load("models/saved/scaler.pkl")

FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "contract_type_score",
    "internet_service_score",
    "payment_delay_days",
    "usage_frequency",
    "satisfaction_score",
    "age"
]


# ---------------------------------------------------
# Request schema (Pydantic validates input automatically)
# ---------------------------------------------------
class CustomerData(BaseModel):
    tenure_months: float = Field(..., example=24.0)
    monthly_charges: float = Field(..., example=65.0)
    total_charges: float = Field(..., example=1560.0)
    num_support_calls: float = Field(..., example=2.0)
    contract_type_score: float = Field(..., example=0.5)
    internet_service_score: float = Field(..., example=0.3)
    payment_delay_days: float = Field(..., example=0.0)
    usage_frequency: float = Field(..., example=0.1)
    satisfaction_score: float = Field(..., example=0.0)
    age: float = Field(..., example=40.0)


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    risk_level: str


# ---------------------------------------------------
# Health check endpoint
# ---------------------------------------------------
@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Churn Prediction API is running"}


# ---------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------
@app.post("/predict", response_model=PredictionResponse)
def predict_churn(data: CustomerData):
    try:
        # Step 1: Dict -> ordered list -> numpy array
        input_dict = data.dict()
        input_values = np.array([[input_dict[f] for f in FEATURE_NAMES]], dtype=np.float32)

        # Step 2: Scale features (SAME scaler used in training - Phase 2)
        input_scaled = scaler.transform(input_values).astype(np.float32)

        # Step 3: ONNX inference
        onnx_inputs = {"input": input_scaled}
        onnx_output = ort_session.run(["output"], onnx_inputs)[0]

        probability = float(onnx_output[0][0])
        prediction = int(probability >= 0.5)

        # Step 4: Business-friendly risk level
        if probability >= 0.7:
            risk_level = "High"
        elif probability >= 0.4:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        return PredictionResponse(
            churn_prediction=prediction,
            churn_probability=round(probability, 4),
            risk_level=risk_level
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------
# Root endpoint (optional, just for friendliness)
# ---------------------------------------------------
@app.get("/")
def root():
    return {"message": "Welcome to the Customer Churn Prediction API. Visit /docs for API documentation."}
