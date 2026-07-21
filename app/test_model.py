import joblib
import numpy as np

model = joblib.load('models/housing_model.pkl')

exemplo = np.array([[3.5, 30.0, 5.0, 1.0, 1000.0, 3.0, 37.5, -122.0]])

pred = model.predict(exemplo)
print("Predição:", pred)