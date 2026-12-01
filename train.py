"""Train an AQI forecasting model from timestamped hourly observations."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "sample_air_quality.csv"
MODEL_PATH = ROOT / "aqi_model.joblib"
FEATURES = (
    ["hour", "dayofweek", "month"]
    + [f"aqi_lag_{lag}" for lag in [1, 2, 3, 6, 12, 24, 48, 72, 168]]
    + ["aqi_roll_mean_24", "aqi_roll_std_24"]
)

def build_supervised(df):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
    df = df.dropna(subset=["timestamp", "aqi"]).sort_values("timestamp").reset_index(drop=True)
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    for lag in [1, 2, 3, 6, 12, 24, 48, 72, 168]:
        df[f"aqi_lag_{lag}"] = df["aqi"].shift(lag)
    df["aqi_roll_mean_24"] = df["aqi"].shift(1).rolling(24).mean()
    df["aqi_roll_std_24"] = df["aqi"].shift(1).rolling(24).std()
    return df.dropna(subset=FEATURES + ["aqi"])

def main():
    df = pd.read_csv(DATA_PATH)
    supervised = build_supervised(df)
    if len(supervised) < 200:
        raise ValueError("At least 200 usable hourly rows are recommended.")
    # Chronological split prevents future observations leaking into training.
    split = int(len(supervised) * 0.8)
    train, test = supervised.iloc[:split], supervised.iloc[split:]
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", RandomForestRegressor(
            n_estimators=250, max_depth=12, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ))
    ])
    model.fit(train[FEATURES], train["aqi"])
    pred = model.predict(test[FEATURES])
    mae = mean_absolute_error(test["aqi"], pred)
    rmse = np.sqrt(mean_squared_error(test["aqi"], pred))
    r2 = r2_score(test["aqi"], pred)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}")
    print(f"Test MAE : {mae:.3f}")
    print(f"Test RMSE: {rmse:.3f}")
    print(f"Test R2  : {r2:.3f}")
    print(f"Test rows: {len(test)}")

if __name__ == "__main__":
    main()
