from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd

from src.features import add_features   # IMPORTANT

app = FastAPI()

# ✅ Enable CORS (for dashboard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = joblib.load("models/model.pkl")


@app.get("/")
def home():
    return {"message": "House Price Prediction API Running"}


@app.post("/predict")
def predict(data: dict):
    try:
        df = pd.DataFrame([data])

        # ✅ Apply SAME feature engineering as training
        df = add_features(df)

        prediction = model.predict(df)

        return {"price": float(prediction[0])}

    except Exception as e:
        return {"error": str(e)}