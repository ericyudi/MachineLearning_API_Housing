from fastapi import FastAPI, HTTPException
from .schemas import HousingFeatures, PredictionResponse
from .model import model

app = FastAPI(
    title="Housing Price Prediction API do Ericão",
    description="API para prever preços de imóveis com base em características da região.",
    version="1.0.0"
)

@app.get("/")
async def root():
    return {"message": "Bem-vindo à API de Previsão de Preços. Use /predict"}

@app.post("/predict", response_model=PredictionResponse)
async def predict(features: HousingFeatures):
    try:
        prediction = model.predict(features)
        return PredictionResponse(prediction=prediction)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# rodar local: uvicorn app.main:app --reload