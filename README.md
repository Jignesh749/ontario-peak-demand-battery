# Ontario Peak-Demand Avoidance with a Battery (Class A Global Adjustment)

Decides, each evening, whether tomorrow is likely to contain one of the province's **five highest demand hours of the year**, and if so which 4-hour window to discharge a battery in. Then it puts a dollar figure on each strategy.

## The problem

Large Ontario electricity users (Class A customers in the Industrial Conservation Initiative) pay their share of the **Global Adjustment**, a large part of the electricity bill, based on their demand during the five system-peak hours of each May–April "base period". A factory that cuts 2 MW during all five peaks can save hundreds of thousands of dollars a year. Nobody knows in advance which hours will be the peaks, though, and every alert costs something: battery cycles, or lost production when curtailing. So the business question is how to catch the peaks with as few alerts as possible.

## Approach

| Part | Detail |
|---|---|
| Data | 7 synthetic base periods of hourly demand driven by temperature (air-conditioning above 20 °C, electric heat below 5 °C), hour of day, weekends and holidays; persistent heat waves; **day-ahead temperature forecasts with realistic error** |
| Forecast | Gradient-boosted model of tomorrow's daily peak (forecast max temperature, calendar, yesterday's actual peak), plus a classifier for *which hour* the peak will fall in |
| Battery window | The 4-hour window that covers the most predicted peak-hour probability |
| Strategies | **Temperature rule**: alert when the forecast high ≥ T. **Forecast rule**: alert when the predicted peak comes within a margin of the bar to beat (the season's running 5th-highest peak, floored at a level learned from earlier seasons). **Oracle**: perfect hindsight |
| Evaluation | Walk-forward over 3 test seasons. Each strategy's settings are tuned on the two seasons before it. Alert budget: 10 days per season |

## Results (3 test seasons = 15 peak hours; 2 MW / 8 MWh battery; $450k per MW-year assumed GA value)

| Strategy | Peaks caught | Alert days | Est. annual saving |
|---|---|---|---|
| Oracle (perfect hindsight) | 15/15 | 7 | $900,000 |
| **Temperature rule (tuned: ≥ 32 °C)** | **12/15** | 23 | **$720,000** |
| ML forecast rule | 11/15 | 21 | $660,000 |

**The honest finding: the simple rule held its own.** The ML forecast is accurate: actual peak days rank 1st–6th of 365 in its predictions, and its average error is under 2% of the peak. But in a system where demand is mostly a function of temperature, a well-tuned temperature threshold captures nearly the same signal. The gap to the oracle has two causes:
1. **Turning a forecast into a stop/go decision without seeing the rest of the season.** Hot days in June can burn the alert budget before the real peaks in July and August.
2. **A 4-hour battery can't cover a 5-hour peak spread.** The five peaks fell anywhere from 2 pm to 7 pm.

Getting here took two failed iterations. The first version used an empty "bar to beat" in early May and spent every alert in the first week. The second tuned on a single season and picked settings that were far too conservative.

**Where ML would earn its place** with real data: signals a temperature rule can't see, such as humidity (humidex), IESO's own day-ahead demand forecast, hourly temperature curves, and solar output behind the meter. Also a budget-pacing policy that learns how many alerts to keep in reserve for late summer.

## Run it

```bash
pip install -e ".[dev]"
ontario-peak-demand-battery --battery-mw 2 --battery-hours 4 --alert-budget 10 --ga-value-per-mw 450000
pytest -q
```

Change `--ga-value-per-mw` to match current Global Adjustment rates. All dollar figures scale linearly with it.

## Tech

Python · pandas · scikit-learn (gradient boosting regression + peak-hour classification) · walk-forward tuning · pytest · GitHub Actions
