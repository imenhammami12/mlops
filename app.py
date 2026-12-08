import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn Prediction API", version="1.0")

# Chargement du modèle au démarrage
try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"Erreur de chargement du modèle : {e}")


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
    return {"message": "Churn Prediction API is running"}


@app.post("/predict")
def predict(features: ChurnFeatures):
    """Effectue une prédiction de churn.

    Args:
        features: caractéristiques du client.

    Returns:
        dict: {"prediction": 0 ou 1} (1 = le client risque de partir).

    Raises:
        HTTPException: si le modèle n'est pas chargé ou en cas d'erreur de prédiction.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        X = pd.DataFrame([features.model_dump()])
        X = X[list(model.feature_names_in_)]  # même ordre qu'à l'entraînement
        prediction = model.predict(X)
        return {"prediction": int(prediction[0])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")