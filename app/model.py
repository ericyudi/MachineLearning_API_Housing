import joblib
import numpy as np
from .schemas import HousingFeatures
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "housing_model.pkl")

class HousingModel:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        self.feature_names = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                              'Population', 'AveOccup', 'Latitude', 'Longitude']

    def predict(self, features: HousingFeatures):
        data = {name: [getattr(features, name)] for name in self.feature_names}
        X = pd.DataFrame(data)  
        pred = self.model.predict(X)[0]
        return float(pred)

# instância global 
model = HousingModel()