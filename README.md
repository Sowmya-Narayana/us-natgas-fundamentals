# US natural gas storage: what moves it, and can you forecast it?

Every Thursday the US government (EIA) publishes how much natural gas went into or out of storage the week before, and gas prices react to it. I wanted to see how well I could forecast that number using only free public data, and whether getting it right actually tells you anything about price.

Everything here runs in Python from free data: EIA for storage, prices, production and power, NOAA for weather.

## What I found

| | |
| --- | --- |
| My best weekly forecast (2021–26, tested honestly) | misses by **11.8 Bcf** on average |
| Just using the 5-year average | misses by 30.7 Bcf |
| Analyst consensus | misses by 7.3 Bcf (they use paid pipeline data) |
| Winter only | 12.5 Bcf vs 51.4 for the 5-year average |
| My numbers vs EIA's own report (4 Dec 2026) | storage and weekly change exact, 5-year average within 3 Bcf |
| Heating demand explained by temperature | R² 0.994 |
| Winter outlook if the weather is normal | storage ends March 2027 around 2,014 Bcf, about 10% above average |

A few things that surprised me:

- **Look-ahead bias is huge here.** My supply-demand model missed by about 12 Bcf when it could see all the data, and 18 Bcf when I only let it use what was actually known each week. Most of that is because EIA's monthly data comes out about two months late.
- **Regional weather beats national weather.** Using temperatures for nine regions of the US instead of one national number cut the winter miss from 15 to 12.5 Bcf and halved the worst miss.
- **Simple beat fancy.** A regularised linear model (ridge) did better than gradient boosting with the same data.
- **A signal can look real and then vanish.** Over the whole sample, my model seemed to know something the analysts didn't (t-stat 4.6). When it had to learn that week by week, the edge mostly went away.

The full write-up is in my research note (link to add).

## How I tested the forecasts

For each week, the model only gets what someone would have known on the Thursday before EIA's release: that week's weather and power-grid data, all past storage reports, and EIA monthly data only once it's three months old. Every model is retrained each week on past data only. I scored them on 310 weeks from January 2021.

## Running it

The easiest way is Google Colab, since it can reach the EIA and NOAA websites. To run it locally:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export EIA_API_KEY="your_key"     # free from https://www.eia.gov/opendata/register.php
```

Then run the scripts in `src/` in this order:

| Script | What it does |
| --- | --- |
| `pull_eia.py` | Downloads storage, prices, production, trade, consumption and grid data from EIA |
| `pull_noaa.py` | Downloads heating and cooling degree days from NOAA |
| `build_weekly.py` | Puts everything on EIA's storage week (Saturday to Friday) in one table |
| `first_look.py` | Storage vs its 5-year range, and the 5-year-average benchmark |
| `checks.py` | Checks my numbers against EIA's report, plus a regional view |
| `balance.py` | The supply-demand balance: production, demand, exports, storage |
| `forecast.py` | Tests the first set of forecasting models week by week |
| `ensemble.py` | Combines those models |
| `price_study.py` | End-of-winter scenarios and rough price ranges |
| `consensus_study.py` | Compares my forecasts with the analyst consensus, and checks the price reaction |
| `forecast_v2.py` | The final model: regional weather, data back to 2010, ridge regression |
| `live_forecast.py` | This week's forecast with a likely range, saved to a running log |

There's also a small dashboard: `streamlit run app.py`.

## What's missing

I'm working with monthly supply data that comes out late, so things like an LNG plant outage don't show up in the balance. The free futures prices from EIA stop in April 2024, and I only have daily closing prices, which makes it hard to see the price reaction to a report that comes out mid-morning.

## Data

- EIA: Weekly Natural Gas Storage Report, natural gas prices, Natural Gas Monthly, Hourly Electric Grid Monitor (EIA-930)
- NOAA Climate Prediction Center: population-weighted degree days for the nine census divisions
- Investing.com economic calendar: analyst consensus for each report (in `data/consensus_investing.csv`)
