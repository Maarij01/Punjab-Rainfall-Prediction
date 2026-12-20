from flask import Flask, request, jsonify, render_template
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import requests

app = Flask(__name__)
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed" / "punjab_rainfall_clean.csv"
METRICS_PATH = ROOT / "reports" / "model_metrics.json"
CLEANING_PATH = ROOT / "reports" / "cleaning_report.json"

CITIES = {
    "Lahore": (31.5204, 74.3587),
    "Faisalabad": (31.4504, 73.1350),
    "Multan": (30.1575, 71.5249),
    "Rawalpindi": (33.5651, 73.0169),
    "Sialkot": (32.4945, 74.5229),
    "Bahawalpur": (29.3956, 71.6836),
    "Gujranwala": (32.1877, 74.1945),
    "Dera Ghazi Khan": (30.0561, 70.6348),
}
FEATURES = [
    "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
    "relative_humidity_2m_mean", "dew_point_2m_mean",
    "surface_pressure_mean", "cloud_cover_mean", "wind_speed_10m_mean",
    "month_sin", "month_cos", "city"
]
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

def load_models():
    classifier_path = MODEL_DIR / "rain_classifier.joblib"
    regressor_path = MODEL_DIR / "rain_amount_regressor.joblib"
    if not classifier_path.exists() or not regressor_path.exists():
        raise FileNotFoundError("Trained model files are missing from the models folder.")
    return joblib.load(classifier_path), joblib.load(regressor_path)

def get_forecast_features(city, days=7):
    lat, lon = CITIES[city]
    weather_features = FEATURES[:-3]  # eight meteorological predictors
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(weather_features),
        "timezone": "Asia/Karachi",
        "forecast_days": days,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
    }
    response = requests.get(FORECAST_URL, params=params, timeout=60)
    response.raise_for_status()
    daily = response.json().get("daily")
    if not daily:
        raise RuntimeError("Weather provider returned no daily forecast data.")
    frame = pd.DataFrame(daily)
    frame["date"] = pd.to_datetime(frame["time"])
    frame["city"] = city
    frame["month_sin"] = np.sin(2 * np.pi * frame["date"].dt.month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["date"].dt.month / 12)
    return frame

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/cities")
def cities():
    return jsonify({"cities": list(CITIES.keys())})

@app.route("/api/predict")
def predict():
    city = request.args.get("city", "").strip()
    if city not in CITIES:
        return jsonify({"error": "Please select one of the eight supported Punjab cities."}), 400
    try:
        classifier, regressor = load_models()
        frame = get_forecast_features(city, 7)
        X = frame[FEATURES]
        probabilities = classifier.predict_proba(X)[:, 1]
        classes = probabilities >= 0.5
        amounts = np.zeros(len(frame), dtype=float)
        if classes.any():
            amounts[classes] = np.maximum(0, regressor.predict(X.loc[classes]))
        results = []
        for i, row in frame.iterrows():
            results.append({
                "date": row["date"].strftime("%Y-%m-%d"),
                "probability": round(float(probabilities[i]) * 100, 2),
                "prediction": "Rain" if bool(classes[i]) else "No Rain",
                "rainfall_mm": round(float(amounts[i]), 2)
            })
        return jsonify({"city": city, "results": results})
    except requests.RequestException as exc:
        return jsonify({"error": f"Weather forecast service error: {exc}"}), 502
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": str(exc)}), 500

@app.route("/api/history")
def history():
    city = request.args.get("city", "All")
    if not DATA_PATH.exists():
        return jsonify({"error": "Cleaned historical dataset is missing."}), 404
    try:
        data = pd.read_csv(DATA_PATH, parse_dates=["date"])
        if city != "All":
            if city not in CITIES:
                return jsonify({"error": "Unknown city."}), 400
            data = data[data["city"] == city]
        if data.empty:
            return jsonify({"error": "No historical records found."}), 404
        data["month"] = data["date"].dt.month
        monthly = data.groupby("month")["precipitation_sum"].mean().reindex(range(1,13), fill_value=0)
        return jsonify({"months": monthly.index.astype(int).tolist(),
                        "rainfall": monthly.round(2).tolist()})
    except Exception as exc:
        app.logger.exception("History request failed")
        return jsonify({"error": str(exc)}), 500

@app.route("/api/metrics")
def metrics():
    if not METRICS_PATH.exists():
        return jsonify({"error": "Model metrics file is missing."}), 404
    with open(METRICS_PATH, encoding="utf-8") as file:
        return jsonify(json.load(file))

@app.route("/api/cleaning")
def cleaning():
    if not CLEANING_PATH.exists():
        return jsonify({"error": "Cleaning report is missing."}), 404
    with open(CLEANING_PATH, encoding="utf-8") as file:
        return jsonify(json.load(file))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
