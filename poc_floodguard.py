"""
FloodGuard AI (35DSAI) - Proof of Concept (PoC)
Includes:
1. Causal chronological split & Persistence baseline (k = 1, 2, 3 days)
2. FastAPI endpoint: GET /api/v1/stations/{station_id}/forecast
"""

from datetime import date, timedelta
from typing import List, Dict
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from sklearn.metrics import mean_absolute_error, mean_squared_error

app = FastAPI(title="FloodGuard AI PoC API", version="0.1.0")


def run_persistence_baseline(df: pd.DataFrame, target_col: str = "discharge_m3s") -> Dict[str, dict]:
    df = df.sort_values("obs_date").reset_index(drop=True)
    n = len(df)
    test_start = int(n * 0.85)
    test_df = df.iloc[test_start:].copy()

    results = {}
    for k in [1, 2, 3]:
        y_true = test_df[target_col].shift(-k).dropna()
        y_pred = test_df.loc[y_true.index, target_col]

        mae = mean_absolute_error(y_true, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        denom = np.sum((y_true - y_true.mean()) ** 2)
        nse = float(1 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else 0.0

        results[f"lead_{k}d"] = {
            "MAE": round(float(mae), 4),
            "RMSE": round(rmse, 4),
            "NSE": round(nse, 4),
            "n_samples": int(len(y_true)),
        }
    return results


MOCK_STATIONS = {
    "ST-001": {
        "name": "Pilot Basin Station 001",
        "danger_threshold_m3s": 120.0,
        "latest_discharge_m3s": 88.5,
        "issue_date": str(date.today()),
    }
}


@app.get("/api/v1/stations/{station_id}/forecast")
def get_station_forecast(station_id: str):
    if station_id not in MOCK_STATIONS:
        raise HTTPException(status_code=404, detail="Station not found")

    station = MOCK_STATIONS[station_id]
    q_now = station["latest_discharge_m3s"]
    issue = date.fromisoformat(station["issue_date"])

    forecasts: List[dict] = []
    for k in [1, 2, 3]:
        forecasts.append({
            "lead_days": k,
            "target_date": str(issue + timedelta(days=k)),
            "model_name": "Persistence",
            "q_pred_m3s": q_now,
            "risk_tier": "HIGH" if q_now >= station["danger_threshold_m3s"] else "MODERATE",
        })

    return {
        "station_id": station_id,
        "station_name": station["name"],
        "danger_threshold_m3s": station["danger_threshold_m3s"],
        "forecasts": forecasts,
    }


if __name__ == "__main__":
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    synth = pd.DataFrame({
        "obs_date": dates,
        "discharge_m3s": 50 + 20 * np.sin(np.arange(200) / 10.0) + np.random.normal(0, 2, 200),
    })
    print("Persistence Baseline Metrics (Synthetic Sanity Check):")
    print(run_persistence_baseline(synth))
