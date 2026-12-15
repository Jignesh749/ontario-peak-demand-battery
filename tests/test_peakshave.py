import pandas as pd

from peakshave.data import generate
from peakshave.strategy import FEATS, daily_table, fit_models, oracle, run_season, top5_hours, window_for


def _season():
    df = generate(years=3)
    d = daily_table(df)
    return df, d


def test_summer_peaks_driven_by_heat():
    df, d = _season()
    peaks = top5_hours(df[df.base_period == d.base_period.max()])
    assert peaks.dt.month.isin([6, 7, 8, 9]).all()


def test_oracle_covers_all_five():
    df, d = _season()
    assert oracle(df[df.base_period == 2020])["peaks_covered"] == 5


def test_budget_is_respected():
    df, d = _season()
    p = d.base_period.max()
    peak_m, sd, hour_m = fit_models(d[d.base_period < p])
    r = run_season(df[df.base_period == p], d[d.base_period == p], "model", 3, 4, peak_m, sd, hour_m, margin_mw=5000)
    assert r["alert_days"] == 3


def test_window_is_contiguous_and_afternoon():
    df, d = _season()
    _, _, hour_m = fit_models(d[d.base_period < d.base_period.max()])
    hot = d[d.month == 7].iloc[[0]]
    w = list(window_for(hour_m, hot.astype({c: float for c in FEATS}), 4))
    assert len(w) == 4 and w == list(range(w[0], w[0] + 4)) and 12 <= w[0] <= 18


def test_no_lookahead_features():
    # features are known the evening before: previous day's actual peak, tomorrow's forecast temperature
    assert "peak_mw" not in FEATS and "prev_peak_mw" in FEATS
