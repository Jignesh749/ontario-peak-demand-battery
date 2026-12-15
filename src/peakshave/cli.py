"""Walk-forward evaluation over several base periods, with settings tuned on the
season before each test season, and the outcome priced in Global Adjustment savings.

Savings logic (Class A Global Adjustment): a facility's share of GA costs is set by
its average demand during the five system-peak hours. Every MW the battery removes
from all five peaks lowers that share; --ga-value-per-mw is an assumption you can
change (order of magnitude for recent years: several hundred thousand $/MW-year)."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from .data import generate
from .strategy import daily_table, fit_models, oracle, run_season


def prior_bar(daily_hist) -> float:
    return float(daily_hist.groupby("base_period").peak_mw.apply(lambda s: s.nlargest(5).min()).min())


def tune(df, daily, test_p, budget, width, n_val: int = 2):
    """Pick settings on the n_val seasons before the test season. Unused alerts within the
    budget cost little, so the score is peaks caught, with ties going to the setting that
    alerts more (a safety margin), not the most conservative one."""
    model_tot, temp_tot = {}, {}
    for val_p in range(test_p - n_val, test_p):
        train = daily[daily.base_period < val_p]
        peak_m, sd, hour_m = fit_models(train)
        vh, vd = df[df.base_period == val_p], daily[daily.base_period == val_p]
        pb = prior_bar(train)
        for pt, f in itertools.product((0, 300, 600), (0.95, 0.97, 1.0)):
            r = run_season(vh, vd, "model", budget, width, peak_m, sd, hour_m, margin_mw=pt, prior_bar=pb * f)
            model_tot[(pt, f)] = model_tot.get((pt, f), 0) + r["peaks_covered"] + 0.001 * r["alert_days"]
        for t in (27, 28, 29, 30, 31, 32):
            r = run_season(vh, vd, "temperature_rule", budget, width, hour_model=hour_m, temp_threshold=t)
            temp_tot[t] = temp_tot.get(t, 0) + r["peaks_covered"] + 0.001 * r["alert_days"]
    return max(model_tot, key=model_tot.get), max(temp_tot, key=temp_tot.get)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--battery-mw", type=float, default=2.0)
    ap.add_argument("--battery-hours", type=int, default=4)
    ap.add_argument("--alert-budget", type=int, default=10, help="max alert days per base period")
    ap.add_argument("--ga-value-per-mw", type=float, default=450_000, help="annual GA saving per MW removed from all 5 peaks")
    ap.add_argument("--test-seasons", type=int, default=3)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    df = generate()
    daily = daily_table(df)
    periods = sorted(daily.base_period.unique())
    rows, totals = [], {"oracle": [0, 0], "temperature_rule": [0, 0], "model": [0, 0]}
    for test_p in periods[-a.test_seasons:]:
        (pt, f), t_thr = tune(df, daily, test_p, a.alert_budget, a.battery_hours)
        train = daily[daily.base_period < test_p]
        peak_m, sd, hour_m = fit_models(train)
        th, td = df[df.base_period == test_p], daily[daily.base_period == test_p]
        res = {"oracle": oracle(th),
               "temperature_rule": run_season(th, td, "temperature_rule", a.alert_budget, a.battery_hours, hour_model=hour_m, temp_threshold=t_thr),
               "model": run_season(th, td, "model", a.alert_budget, a.battery_hours, peak_m, sd, hour_m, margin_mw=pt, prior_bar=prior_bar(train) * f)}
        for k, r in res.items():
            totals[k][0] += r["peaks_covered"]
            totals[k][1] += r["alert_days"]
        rows.append({"base_period": f"{test_p}-{test_p + 1}", "tuned_temp_threshold_c": t_thr, "tuned_model": {"margin_mw": pt, "bar_factor": f}, **res})

    n = 5 * a.test_seasons
    summary = {k: {"peaks_covered": f"{c}/{n}", "alert_days": d,
                   "avg_annual_saving_cad": round(a.battery_mw * a.ga_value_per_mw * c / n, -3)} for k, (c, d) in totals.items()}
    report = {"summary_over_test_seasons": summary, "per_season": rows,
              "assumptions": {"battery_mw": a.battery_mw, "battery_hours": a.battery_hours, "alert_budget": a.alert_budget,
                              "ga_value_per_mw": a.ga_value_per_mw}}
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
