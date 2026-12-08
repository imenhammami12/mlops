import os

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_URL = os.getenv("MODEL_URL", "http://localhost:8001")

app = FastAPI(title="Churn API (gateway)", version="1.0")


class ChurnFeatures(BaseModel):
    CreditScore: int = Field(..., examples=[600])
    Gender: int = Field(..., description="0 = Female, 1 = Male", examples=[1])
    Age: int = Field(..., examples=[40])
    Tenure: int = Field(..., examples=[3])
    Balance: float = Field(..., examples=[60000.0])
    NumOfProducts: int = Field(..., examples=[2])
    HasCrCard: int = Field(..., description="0 ou 1", examples=[1])
    IsActiveMember: int = Field(..., description="0 ou 1", examples=[1])
    EstimatedSalary: float = Field(..., examples=[50000.0])


@app.get("/")
def index():
    return {"message": "Churn API gateway is running"}


@app.get("/health")
def health():
    """Vérifie que le conteneur model est joignable."""
    try:
        r = requests.get(f"{MODEL_URL}/", timeout=5)
        return {"api": "ok", "model": r.json()}
    except requests.RequestException as e:
        raise HTTPException(status_code=503, detail=f"Model injoignable : {e}")


@app.post("/predict")
def predict(features: ChurnFeatures):
    """Transmet la requête au conteneur model et renvoie sa prédiction."""
    try:
        r = requests.post(
            f"{MODEL_URL}/predict", json=features.model_dump(), timeout=10
        )
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Erreur du service model : {e}")