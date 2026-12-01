import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "aqi_model.joblib"
DATA_PATH = ROOT / "sample_air_quality.csv"

st.set_page_config(page_title="Air Quality Forecasting", page_icon="🌫️", layout="wide")
st.title("🌫️ Air Quality Forecasting")
st.caption("Forecast the next 24 hourly AQI values using recent air-quality observations.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def prepare_features(frame):
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    required = ["aqi", "pm25", "pm10", "no2", "so2", "co", "o3"]
    for col in required:
        if col not in frame:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame

model = load_model()
if model is None:
    st.warning("Model not found. Run `python train.py` in the project folder, then refresh this page.")
    st.stop()

st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
if uploaded is not None:
    raw = pd.read_csv(uploaded)
    source_name = uploaded.name
else:
    raw = pd.read_csv(DATA_PATH)
    source_name = "Bundled demonstration dataset"

data = prepare_features(raw)
st.sidebar.caption(f"Data source: {source_name}")
if data.empty or data["aqi"].dropna().empty:
    st.error("The CSV must contain a valid timestamp column and numeric AQI observations.")
    st.stop()

st.sidebar.markdown("**Expected columns:** timestamp, aqi, pm25, pm10, no2, so2, co, o3")
st.sidebar.caption("Missing pollutant columns are filled using recent median values.")

latest = data.dropna(subset=["aqi"]).iloc[-1]
c1, c2, c3 = st.columns(3)
c1.metric("Latest recorded AQI", f"{latest['aqi']:.0f}")
c2.metric("Latest observation", latest["timestamp"].strftime("%d %b %Y, %H:%M"))
c3.metric("Rows loaded", f"{len(data):,}")

# Build recursive hourly predictions. The trained model uses lag and time features.
pollutants = ["pm25", "pm10", "no2", "so2", "co", "o3"]
history = data.dropna(subset=["aqi"]).copy()
for col in pollutants:
    history[col] = history[col].fillna(history[col].median())
history = history.tail(168).reset_index(drop=True)

def make_row(hist, timestamp):
    vals = {"hour": timestamp.hour, "dayofweek": timestamp.dayofweek, "month": timestamp.month}
    for lag in [1, 2, 3, 6, 12, 24, 48, 72, 168]:
        vals[f"aqi_lag_{lag}"] = float(hist["aqi"].iloc[-lag]) if len(hist) >= lag else float(hist["aqi"].iloc[-1])
    vals["aqi_roll_mean_24"] = float(hist["aqi"].tail(24).mean())
    vals["aqi_roll_std_24"] = float(hist["aqi"].tail(24).std(ddof=0))
    return pd.DataFrame([vals])

horizon = st.slider("Forecast horizon (hours)", min_value=1, max_value=24, value=24)
preds = []
hist = history.copy()
last_time = pd.to_datetime(hist["timestamp"].iloc[-1])
for step in range(1, horizon + 1):
    next_time = last_time + pd.Timedelta(hours=step)
    x = make_row(hist, next_time)
    pred = float(model.predict(x)[0])
    pred = max(0, pred)
    preds.append({"timestamp": next_time, "forecast_aqi": round(pred, 1)})
    new = {col: float(hist[col].iloc[-1]) for col in pollutants}
    new.update({"timestamp": next_time, "aqi": pred})
    hist = pd.concat([hist, pd.DataFrame([new])], ignore_index=True)

forecast = pd.DataFrame(preds)
st.subheader("AQI forecast")
left, right = st.columns([2, 1])
with left:
    fig, ax = plt.subplots(figsize=(10, 4))
    recent = data.dropna(subset=["aqi"]).tail(48)
    ax.plot(recent["timestamp"], recent["aqi"], label="Recorded AQI")
    ax.plot(forecast["timestamp"], forecast["forecast_aqi"], marker="o", label="Forecast AQI")
    ax.set_xlabel("Time")
    ax.set_ylabel("AQI")
    ax.set_title("Recent observations and forecast")
    ax.legend()
    ax.grid(alpha=.25)
    fig.autofmt_xdate()
    st.pyplot(fig)
with right:
    st.metric("Next-hour forecast", f"{forecast.iloc[0]['forecast_aqi']:.1f}")
    st.metric("Forecast average", f"{forecast['forecast_aqi'].mean():.1f}")
    st.dataframe(forecast, use_container_width=True, hide_index=True)

st.download_button(
    "Download forecast CSV",
    forecast.to_csv(index=False).encode("utf-8"),
    file_name="aqi_forecast.csv",
    mime="text/csv"
)
st.info("This is a demonstration forecasting model. Forecasts depend on the quality and frequency of input data; they are not official health or regulatory alerts.")
