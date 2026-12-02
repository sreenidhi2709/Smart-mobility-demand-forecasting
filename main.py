from datetime import date as date_type, datetime
from pathlib import Path
from typing import Optional
import math

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "random_forest_bike_demand.pkl"
CLUSTER_PATH = BASE_DIR / "clustering_bike_demand.joblib"

# These files are created by running the final save cell in the notebook.
model = joblib.load(MODEL_PATH)
cluster_data = joblib.load(CLUSTER_PATH)

cluster_model = cluster_data["model"]
cluster_scaler = cluster_data["scaler"]
cluster_features = cluster_data["features"]
cluster_labels = cluster_data["label_map"]

# Use the exact columns and order used when the notebook trained the model.
FEATURES = list(model.feature_names_in_)

app = FastAPI(title="Smart Mobility Demand Forecasting API")

# Allows a separately hosted HTML/CSS/JS frontend to call this API.
# For production, replace "*" with the exact frontend origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Open-Meteo coordinates for the Capital Bikeshare dataset's Washington, DC context.
LOCATION_NAME = "Washington, DC"
LATITUDE = 38.9072
LONGITUDE = -77.0369
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
CAPACITY_BUFFER = 0.15


class BikeInput(BaseModel):
    yr: int = Field(..., ge=0, le=1, description="0 = 2011, 1 = 2012")
    mnth: int = Field(..., ge=1, le=12)
    hr: int = Field(..., ge=0, le=23)
    holiday: int = Field(..., ge=0, le=1)
    weekday: int = Field(..., ge=0, le=6, description="0 = Sunday")
    workingday: int = Field(..., ge=0, le=1)
    weathersit: int = Field(..., ge=1, le=4, description="1 clear, 2 mist, 3 light rain/snow, 4 heavy rain/snow")
    season: int = Field(..., ge=1, le=4, description="1 spring, 2 summer, 3 fall, 4 winter")
    temp: float = Field(..., ge=0, le=1, description="Normalized temperature (0-1)")
    hum: float = Field(..., ge=0, le=1, description="Normalized humidity (0-1)")
    windspeed: float = Field(..., ge=0, le=1, description="Normalized wind speed (0-1)")


class WhatIfInput(BaseModel):
    date: str = Field(..., description="Date in YYYY-MM-DD format")
    hour: int = Field(10, ge=0, le=23)
    holiday: int = Field(0, ge=0, le=1)
    temperature_c: Optional[float] = Field(None, ge=-50, le=60)
    humidity_pct: Optional[float] = Field(None, ge=0, le=100)
    wind_speed_kmh: Optional[float] = Field(None, ge=0, le=250)
    weather_situation: Optional[int] = Field(None, ge=1, le=4)


def build_features(d: dict) -> pd.DataFrame:
    """Repeat the notebook's feature engineering in the same feature order."""
    row = {
        "yr": d["yr"],
        "mnth": d["mnth"],
        "hr": d["hr"],
        "holiday": d["holiday"],
        "weekday": d["weekday"],
        "workingday": d["workingday"],
        "temp": d["temp"],
        "hum": d["hum"],
        "windspeed": d["windspeed"],
        "hr_sin": np.sin(2 * np.pi * d["hr"] / 24),
        "hr_cos": np.cos(2 * np.pi * d["hr"] / 24),
        "mnth_sin": np.sin(2 * np.pi * d["mnth"] / 12),
        "mnth_cos": np.cos(2 * np.pi * d["mnth"] / 12),
        "rush_hour": int(d["hr"] in [7, 8, 9, 16, 17, 18, 19])
    }

    for category in (1, 2, 3, 4):
        row[f"wx_{category}"] = int(d["weathersit"] == category)
        row[f"ssn_{category}"] = int(d["season"] == category)

    missing = [feature for feature in FEATURES if feature not in row]
    if missing:
        raise RuntimeError(f"Notebook/API feature mismatch. Missing: {missing}")

    return pd.DataFrame([[row[feature] for feature in FEATURES]], columns=FEATURES)


def weather_code_to_situation(code: int) -> int:
    """Approximate Open-Meteo WMO codes into the UCI dataset's 4 weather groups."""
    code = int(code)

    if code in [0, 1]:
        return 1
    if code in [2, 3, 45, 48]:
        return 2
    if code in [65, 67, 75, 82, 86, 95, 96, 99]:
        return 4
    if code in [51, 53, 55, 56, 57, 61, 63, 66, 68, 69, 71, 73, 77, 80, 81, 85]:
        return 3

    return 2


def get_season(month: int) -> int:
    """UCI Bike Sharing season labels: 1=spring, 2=summer, 3=fall, 4=winter."""
    if month in [3, 4, 5]:
        return 1
    if month in [6, 7, 8]:
        return 2
    if month in [9, 10, 11]:
        return 3
    return 4


def fetch_weather_for_hour(selected_date: date_type, hour: int) -> dict:
    """Fetch the forecast for one local date/hour from Open-Meteo."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
        "timezone": "auto",
        "forecast_days": 16
    }

    try:
        response = requests.get(OPEN_METEO_URL, params=params, timeout=20)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Weather service could not be reached: {error}"
        )

    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    requested_time = f"{selected_date.isoformat()}T{hour:02d}:00"

    try:
        index = times.index(requested_time)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="The selected date/hour is outside the available forecast. Choose a date within the next 16 days."
        )

    try:
        temperature = float(hourly["temperature_2m"][index])
        humidity = float(hourly["relative_humidity_2m"][index])
        wind_speed = float(hourly["wind_speed_10m"][index])
        weather_code = int(hourly["weather_code"][index])
    except (KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(
            status_code=502,
            detail="The weather service returned incomplete hourly weather data."
        )

    return {
        "time": requested_time,
        "temperature_c": temperature,
        "humidity_pct": humidity,
        "wind_speed_kmh": wind_speed,
        "weather_code": weather_code,
        "weather_situation": weather_code_to_situation(weather_code)
    }


def make_model_input(
    selected_date: date_type,
    hour: int,
    holiday: int,
    temperature_c: float,
    humidity_pct: float,
    wind_speed_kmh: float,
    weather_situation: int
) -> pd.DataFrame:
    """Create the same engineered feature row that the notebook trained on."""
    month = selected_date.month
    weekday = (selected_date.weekday() + 1) % 7  # Dataset: Sunday=0
    workingday = int(weekday not in [0, 6] and holiday == 0)
    season = get_season(month)

    values = {
        "yr": int(selected_date.year >= 2012),
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        # Match the normalization used in the notebook's weather simulator.
        "temp": temperature_c / 41.0,
        "hum": humidity_pct / 100.0,
        "windspeed": wind_speed_kmh / 67.0,
        "weathersit": weather_situation,
        "season": season
    }
    return build_features(values)


def predict_demand_and_cluster(model_input: pd.DataFrame) -> dict:
    """Return the Random Forest estimate and its K-Means demand profile."""
    predicted_demand = max(0.0, float(model.predict(model_input)[0]))

    cluster_input = pd.DataFrame([{
        "avg_cnt": predicted_demand,
        "avg_temp": float(model_input.iloc[0]["temp"]),
        "avg_hum": float(model_input.iloc[0]["hum"]),
        "hr": int(model_input.iloc[0]["hr"])
    }])[cluster_features]

    scaled_cluster_input = cluster_scaler.transform(cluster_input)
    cluster_id = int(cluster_model.predict(scaled_cluster_input)[0])
    demand_level = cluster_labels[cluster_id]

    return {
        "predicted_rentals": round(predicted_demand),
        "cluster_id": cluster_id,
        "demand_level": demand_level,
        "recommended_capacity": math.ceil(predicted_demand * (1 + CAPACITY_BUFFER))
    }


@app.get("/")
def home():
    return {
        "message": "Smart Mobility Demand Forecasting API is running.",
        "documentation": "/docs",
        "endpoints": ["/predict", "/cluster", "/api/weather", "/api/what-if", "/api/model-info"]
    }


@app.post("/predict")
def predict(data: BikeInput):
    model_input = build_features(data.model_dump())
    predicted = max(0.0, float(model.predict(model_input)[0]))
    return {"predicted_rentals": round(predicted)}


@app.post("/cluster")
def predict_cluster(data: BikeInput):
    model_input = build_features(data.model_dump())
    return predict_demand_and_cluster(model_input)


@app.get("/api/weather")
def get_live_weather(date: str, hour: int = 10):
    """Get live forecast weather for a selected date and hour."""
    if not 0 <= hour <= 23:
        raise HTTPException(status_code=422, detail="Hour must be between 0 and 23.")

    try:
        selected_date = datetime.strptime(date, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=422, detail="Date must use YYYY-MM-DD format.")

    weather = fetch_weather_for_hour(selected_date, hour)
    return {
        "location": LOCATION_NAME,
        "weather": weather,
        "note": "Open-Meteo forecast values for the selected local date and hour."
    }


@app.post("/api/what-if")
def run_what_if(data: WhatIfInput):
    """Compare API-weather demand with a user-edited weather scenario."""
    try:
        selected_date = datetime.strptime(data.date, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=422, detail="Date must use YYYY-MM-DD format.")

    # Fetch the real forecast as the baseline.
    baseline_weather = fetch_weather_for_hour(selected_date, data.hour)

    # Use API values unless the user supplied a scenario override.
    scenario_weather = {
        "temperature_c": (
            data.temperature_c if data.temperature_c is not None
            else baseline_weather["temperature_c"]
        ),
        "humidity_pct": (
            data.humidity_pct if data.humidity_pct is not None
            else baseline_weather["humidity_pct"]
        ),
        "wind_speed_kmh": (
            data.wind_speed_kmh if data.wind_speed_kmh is not None
            else baseline_weather["wind_speed_kmh"]
        ),
        "weather_situation": (
            data.weather_situation if data.weather_situation is not None
            else baseline_weather["weather_situation"]
        )
    }

    baseline_input = make_model_input(
        selected_date, data.hour, data.holiday,
        baseline_weather["temperature_c"],
        baseline_weather["humidity_pct"],
        baseline_weather["wind_speed_kmh"],
        baseline_weather["weather_situation"]
    )
    scenario_input = make_model_input(
        selected_date, data.hour, data.holiday,
        scenario_weather["temperature_c"],
        scenario_weather["humidity_pct"],
        scenario_weather["wind_speed_kmh"],
        scenario_weather["weather_situation"]
    )

    baseline_result = predict_demand_and_cluster(baseline_input)
    scenario_result = predict_demand_and_cluster(scenario_input)

    difference = (
        scenario_result["predicted_rentals"]
        - baseline_result["predicted_rentals"]
    )
    baseline_demand = baseline_result["predicted_rentals"]
    percentage_change = (
        (difference / baseline_demand) * 100 if baseline_demand else 0.0
    )

    return {
        "success": True,
        "location": LOCATION_NAME,
        "date": data.date,
        "hour": data.hour,
        "baseline": {
            **baseline_result,
            "weather": baseline_weather
        },
        "scenario": {
            **scenario_result,
            "weather": scenario_weather
        },
        "comparison": {
            "demand_difference": difference,
            "percentage_change": round(percentage_change, 2),
            "capacity_buffer_percent": int(CAPACITY_BUFFER * 100)
        },
        "model_assumptions": {
            "training_dataset": "UCI Bike Sharing Dataset, hourly records from 2011-2012",
            "year_feature": "The model's binary year feature is set to 1 for dates from 2012 onward.",
            "forecast_warning": "A 2011-2012 model is a historical-pattern demonstration, not a validated 2026 demand forecast.",
            "weather_mapping": "Open-Meteo WMO codes are approximately mapped to the dataset's four weather categories."
        }
    }


@app.get("/api/model-info")
def model_info():
    return {
        "algorithm": "RandomForestRegressor",
        "features": FEATURES,
        "target": "cnt (hourly bike rentals)",
        "clustering": "K-Means demand profiles",
        "cluster_features": cluster_features,
        "capacity_buffer_percent": int(CAPACITY_BUFFER * 100),
        "training_period": "2011-2012",
        "warning": "Historical-data demonstration only; not validated for current-year forecasting."
    }
