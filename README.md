# California house value prediction API

Enter eight neighbourhood measurements in a [browser form](app/static/index.html) or send them to a FastAPI endpoint to estimate the median house value in US dollars.

The [API](app/main.py) loads a scikit-learn model once at startup. [Pydantic](app/schemas.py) checks the incoming values, including latitude and longitude bounds. The handler orders the features, multiplies the model output by 100,000 and rounds the result to cents.

## Run locally

**Model required.** Place a trusted `model.joblib` in the repository root alongside `requirements.txt`. The model is excluded from Git. A fresh clone needs this file before the server can start.

Use a model trained with the eight inputs in the order shown below and a target measured in units of $100,000. A model trained directly on dollar values would give incorrectly scaled results.

From the repository root in Bash, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Open the [prediction form](http://127.0.0.1:8000/) or [interactive API documentation](http://127.0.0.1:8000/docs).

## Try a prediction

In another terminal, check the server and submit a sample neighbourhood.

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "median_income": 4.5,
    "house_age": 25,
    "average_rooms": 5.8,
    "average_bedrooms": 1.1,
    "population": 1200,
    "average_occupancy": 2.9,
    "latitude": 34.05,
    "longitude": -118.24
  }'
```

A successful response contains a numeric `predicted_price`. To check validation, change the latitude to `95` and repeat the request. The expected response is HTTP 422.

## Scope

This is a model deployment exercise. Neighbourhood averages cannot capture the condition or amenities of an individual property. The estimate should be interpreted at neighbourhood level.
