from contextlib import asynccontextmanager
from pathlib import Path

import joblib

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.schemas import HouseInput, PredictionResponse


# Define file locations
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model.joblib"


# Load the model when the application starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    yield


# Create FastAPI application
app = FastAPI(
    title="House Price Prediction API",
    description="Predict California house values using Machine Learning",
    version="1.0.0",
    lifespan=lifespan
)


# Homepage
@app.get("/")
def home():

    return FileResponse(
        BASE_DIR / "app" / "static" / "index.html"
    )


# Health check endpoint
@app.get("/health")
def health():

    return {"status": "healthy"}


# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
def predict(data: HouseInput):

    features = [[
        data.median_income,
        data.house_age,
        data.average_rooms,
        data.average_bedrooms,
        data.population,
        data.average_occupancy,
        data.latitude,
        data.longitude
    ]]

    prediction = app.state.model.predict(features)

    predicted_price = float(prediction[0]) * 100000

    return {
        "predicted_price": round(predicted_price, 2)
    }