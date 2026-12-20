"""
FloodGuard AI (35DSAI) - Milestone 6 PoC
Persistence Baseline Model for Water Level / Flood Forecasting
"""

import pandas as pd
import numpy as np


def persistence_forecast(series: pd.Series, horizon_days: int = 1) -> pd.Series:
    """
    Predicts future value at t + horizon_days using the last observed value at t.
    """
    return series.shift(horizon_days)


def evaluate_mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    valid = y_true.notna() & y_pred.notna()
    return float(np.mean(np.abs(y_true[valid] - y_pred[valid])))


if __name__ == "__main__":
    # Sample chronological series for PoC verification
    sample_water_levels = pd.Series([1.2, 1.3, 1.5, 2.4, 3.1, 2.8, 2.0])
    for k in [1, 2, 3]:
        preds = persistence_forecast(sample_water_levels, horizon_days=k)
        mae = evaluate_mae(sample_water_levels, preds)
        print(f"Horizon k={k} day(s) | Persistence MAE: {mae:.3f}")
