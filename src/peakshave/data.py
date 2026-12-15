"""Synthetic hourly Ontario-style system demand with day-ahead temperature forecasts.

Demand is driven by temperature (air-conditioning in summer, electric heating in
winter), hour of day, weekends and holidays, plus noise. Each "base period" runs
May 1 to April 30, the window over which Ontario's Class A Global Adjustment
picks the five highest system-demand hours (5CP)."""
from __future__ import annotations

import numpy as np
import pandas as pd

HOLIDAYS = {(1, 1), (7, 1), (12, 25), (12, 26), (8, 5), (9, 2), (5, 20), (10, 14)}  # approx. fixed dates


def generate(start: str = "2019-05-01", years: int = 7, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=years * 365 * 24, freq="h")
    n = len(idx)
    doy = idx.dayofyear.to_numpy()
    hour = idx.hour.to_numpy()
    # daily mean temperature: seasonal cycle + persistent weather anomaly (heat waves)
    days = n // 24
    anom = np.zeros(days)
    for d in range(1, days):
        anom[d] = 0.8 * anom[d - 1] + rng.normal(0, 2.6)
    daily_mean = 8 + 14 * np.sin(2 * np.pi * (np.arange(days) + pd.Timestamp(start).dayofyear - 110) / 365) + anom
    temp = np.repeat(daily_mean, 24) + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.8, n)

    weekend = idx.dayofweek.to_numpy() >= 5
    holiday = np.array([(m, d) in HOLIDAYS for m, d in zip(idx.month, idx.day)])
    shape = 1 + 0.12 * np.sin(2 * np.pi * (hour - 11) / 24) - 0.10 * ((hour <= 5) | (hour >= 23))
    cooling = 520 * np.clip(temp - 20, 0, None) ** 1.15
    heating = 160 * np.clip(5 - temp, 0, None)
    demand = (14_500 * shape + cooling + heating) * np.where(weekend | holiday, 0.9, 1.0) + rng.normal(0, 180, n)

    df = pd.DataFrame({"ts": idx, "temp_c": temp.round(1), "demand_mw": demand.round(0), "weekend": weekend, "holiday": holiday})
    # day-ahead forecast of the daily max temperature has error that grows in volatile weather
    dmax = df.groupby(df.ts.dt.date)["temp_c"].transform("max")
    fc_err = np.repeat(rng.normal(0, 1.8, days), 24)
    df["fcst_max_temp_c"] = (dmax + fc_err).round(1)
    df["base_period"] = np.where(idx.month >= 5, idx.year, idx.year - 1)
    return df
