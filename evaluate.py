"""Evaluate the trained model on a chronological hold-out test set."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from train import build_supervised, FEATURES

ROOT = Path(__file__).resolve().parent
data = pd.read_csv(ROOT / "sample_air_quality.csv")
df = build_supervised(data)
split = int(len(df) * 0.8)
test = df.iloc[split:]
model_path = ROOT / "aqi_model.joblib"
if not model_path.exists():
    raise FileNotFoundError("Run `python train.py` before evaluation.")
model = joblib.load(model_path)
pred = model.predict(test[FEATURES])
print("Hold-out evaluation")
print(f"MAE : {mean_absolute_error(test['aqi'], pred):.3f}")
print(f"RMSE: {np.sqrt(mean_squared_error(test['aqi'], pred)):.3f}")
print(f"R²  : {r2_score(test['aqi'], pred):.3f}")
