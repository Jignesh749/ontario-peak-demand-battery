"""Day-ahead peak forecasting and alert/dispatch strategies.

Each evening the operator decides whether tomorrow is a likely top-5 system-peak
day and, if so, schedules the battery (or curtailment) over the hours most likely
to contain the daily peak. Alerts are limited by a budget (battery cycles,
production lost to curtailment)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier


def daily_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(date=df.ts.dt.date)
    g = d.groupby("date")
    out = pd.DataFrame({
        "peak_mw": g.demand_mw.max(), "peak_hour": g.apply(lambda x: x.loc[x.demand_mw.idxmax(), "ts"].hour, include_groups=False),
        "fcst_max_temp_c": g.fcst_max_temp_c.first(), "weekend": g.weekend.first(), "holiday": g.holiday.first(),
        "base_period": g.base_period.first(),
    })
    out.index = pd.to_datetime(out.index)
    out["month"] = out.index.month
    out["doy"] = out.index.dayofyear
    out["prev_peak_mw"] = out.peak_mw.shift(1).bfill()          # known the evening before
    out["prev_max_temp_c"] = out.fcst_max_temp_c.shift(1).bfill()
    return out


FEATS = ["fcst_max_temp_c", "weekend", "holiday", "month", "doy", "prev_peak_mw", "prev_max_temp_c"]


def fit_models(train: pd.DataFrame):
    peak = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
    peak.fit(train[FEATS], train.peak_mw)
    resid_sd = float(np.std(train.peak_mw - peak.predict(train[FEATS])) * 1.25)   # inflate in-sample error
    hour = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(train[FEATS], train.peak_hour)
    return peak, resid_sd, hour


def top5_hours(df: pd.DataFrame) -> pd.Series:
    return df.nlargest(5, "demand_mw").ts


def window_for(hour_model, row: pd.DataFrame, width: int) -> range:
    """Battery window centred on the most likely peak hour, shifted to cover the most probability."""
    p = hour_model.predict_proba(row[FEATS])[0]
    classes = list(hour_model.classes_)
    probs = np.zeros(24)
    probs[classes] = p
    starts = [(probs[s:s + width].sum(), s) for s in range(0, 24 - width + 1)]
    return range(max(starts)[1], max(starts)[1] + width)


def run_season(season_hours: pd.DataFrame, daily: pd.DataFrame, policy: str, budget: int, width: int,
               peak_model=None, resid_sd=None, hour_model=None, temp_threshold: float = 30.0, margin_mw: float = 300.0,
               prior_bar: float = 0.0):
    """Walk through the base period day by day. Returns alert days and the hours covered."""
    alerts, covered, running_top = [], set(), []
    for day, row in daily.iterrows():
        rowdf = row.to_frame().T.astype({c: float for c in FEATS})
        if len(alerts) < budget:
            if policy == "temperature_rule":
                fire = row.fcst_max_temp_c >= temp_threshold and not row.weekend and not row.holiday
            elif policy == "model":
                mu = peak_model.predict(rowdf[FEATS])[0]
                # bar to beat: the 5th-highest daily peak so far, but never below a level
                # learned from earlier seasons (early in May the running bar is meaninglessly low).
                # Alert when tomorrow's forecast peak comes within margin_mw of the bar.
                bar = max(sorted(running_top)[-5] if len(running_top) >= 5 else 0, prior_bar)
                fire = mu >= bar - margin_mw
            else:
                raise ValueError(policy)
            if fire:
                hours = window_for(hour_model, rowdf, width) if hour_model is not None else range(13, 13 + width)
                alerts.append(day)
                covered.update(pd.Timestamp(day) + pd.Timedelta(hours=h) for h in hours)
        running_top.append(row.peak_mw)
    actual = set(top5_hours(season_hours))
    return {"alert_days": len(alerts), "peaks_covered": len(actual & covered)}


def oracle(season_hours: pd.DataFrame) -> dict:
    return {"alert_days": int(top5_hours(season_hours).dt.date.nunique()), "peaks_covered": 5}
