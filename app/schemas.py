from pydantic import BaseModel, Field
from typing import List

class HousingFeatures(BaseModel):
    MedInc: float = Field(..., example=3.5, description="Renda média na região")
    HouseAge: float = Field(..., example=30.0)
    AveRooms: float = Field(..., example=5.0)
    AveBedrms: float = Field(..., example=1.0)
    Population: float = Field(..., example=1000.0)
    AveOccup: float = Field(..., example=3.0)
    Latitude: float = Field(..., example=37.5)
    Longitude: float = Field(..., example=-122.0)

class PredictionResponse(BaseModel):
    prediction: float = Field(..., description="Preço previsto (em $100.000)")
    # intervalo de confiança ou outras métricas