from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()

with open("agrimind_crop_model.pkl", "rb") as f:
    model = pickle.load(f)

class CropInput(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

@app.post("/predict")
def predict(data: CropInput):
    # Your model expects: N, P, K, temperature, humidity, ph, rainfall 
    features = np.array([[data.N, data.P, data.K, data.temperature, 
                          data.humidity, data.ph, data.rainfall]])
    prediction = model.predict(features)
    return {"recommended_crop": prediction[0]}