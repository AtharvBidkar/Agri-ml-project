import pandas as pd
import joblib
import requests
import os
import numpy as np

# ---------------- BASE PATH ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- LOAD DATA ----------------
df = pd.read_csv(os.path.join(BASE_DIR, "data/organic_crop_data_with_target.csv"), encoding="utf-8")
df["Crop_Name"] = df["Crop_Name"].astype(str).str.strip().str.title()

model = joblib.load(os.path.join(BASE_DIR, "model/organic_rf_model.pkl"))
le_crop = joblib.load(os.path.join(BASE_DIR, "model/crop_label_encoder.pkl"))

API_KEY = os.getenv("API_KEY")   # 🔴 put your key

# ---------------- HELPERS ----------------
def convert_numpy(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj

def fetch_weather(place):
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={place},IN&appid={API_KEY}&units=metric"
        r = requests.get(url)

        if r.status_code != 200:
            return None

        return r.json()
    except:
        return None

def get_crop_row(crop_name):
    row = df[df["Crop_Name"] == crop_name]
    if row.empty:
        return None
    return row.iloc[0]

# ---------------- MAIN FUNCTION ----------------
def generate_farming_output(state, district, city, crop_name):

    crop_name = crop_name.strip().title()
    crop_row = get_crop_row(crop_name)

    if crop_row is None:
        return {"error": "Crop not found"}

    # Weather
    weather = fetch_weather(city)

    if weather and "main" in weather:
        current_temp = weather["main"]["temp"]
    else:
        current_temp = None

    # Convert numpy safely
    ideal_min = convert_numpy(crop_row["Temperature_Min_C"])
    ideal_max = convert_numpy(crop_row["Temperature_Max_C"])

    is_ideal = None
    if current_temp is not None:
        is_ideal = ideal_min <= current_temp <= ideal_max

    # ---------------- FINAL RESPONSE ----------------
    return {
        "location": {
            "state": str(state),
            "district": str(district),
            "city": str(city)
        },
        "weather": {
            "current_temperature": float(current_temp) if current_temp is not None else None,
            "ideal_min": float(ideal_min),
            "ideal_max": float(ideal_max),
            "is_ideal": bool(is_ideal) if is_ideal is not None else None
        },
        "farming_path": {
            "sowing_season": str(crop_row["Sowing_Season"]),
            "fertilizers": str(crop_row["Organic_Fertilizers"]),
            "pest_management": str(crop_row["Pest_Management"]),
            "watering": str(crop_row["Watering_Frequency"]),
            "harvest_days": int(crop_row["Harvest_Days"]),
            "growth_stages": str(crop_row["Growth_Stages_Detailed"])
        },
        "tips": [
            str(tip.strip())
            for tip in str(crop_row["Additional_Tips"]).split(";")
        ]
    }