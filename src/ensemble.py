"""Week 3b: combine models that win in different seasons.

Run:  python src/ensemble.py   (after forecast.py)

Three ways to combine, all using only past information:
  E1 Simple average of weather regression (2) and gradient boosting (4)
  E2 Season switch: weather regression in Nov-Mar, gradient boosting in Apr-Oct.
     (Caution: we picked this split after seeing Week 3's results, so it carries a little
     hindsight. E3 avoids that.)
  E3 Adaptive weights: each week, weight models 2, 3b and 4 by 1 / (their average miss over
     the previous 26 weeks). Better recent performers get more weight automatically.
"""
import numpy as np
import pandas as pd

from config import OUTPUTS

full = pd.read_csv(OUTPUTS / "forecasts_walkforward.csv", parse_dates=["week_ending"], index_col="week_ending")
full = full.drop(columns=[c for c in ["e1_avg", "e2_season", "e3_adaptive"] if c in full])
fc = full[full.index >= "2021-01-01"].dropna(subset=["m2_weather", "m4_gbm", "m3b_balance_bc", "m1_benchmark"])
winter = fc.index.month.isin([11, 12, 1, 2, 3])

fc["e1_avg"] = (fc["m2_weather"] + fc["m4_gbm"]) / 2
fc["e2_season"] = np.where(winter, fc["m2_weather"], fc["m4_gbm"])
models = ["m2_weather", "m3b_balance_bc", "m4_gbm"]
past_mae = {c: (fc["actual"] - fc[c]).abs().shift(1).rolling(26, min_periods=8).mean() for c in models}
wts = pd.DataFrame({c: 1 / past_mae[c] for c in models})
wts = wts.div(wts.sum(axis=1), axis=0)
fc["e3_adaptive"] = sum(wts[c] * fc[c] for c in models)
fc["e3_adaptive"] = fc["e3_adaptive"].fillna(fc["e1_avg"])

names = {"m1_benchmark": "1 Benchmark", "m2_weather": "2 Weather regression", "m4_gbm": "4 Gradient boosting",
         "e1_avg": "E1 Average of 2 and 4", "e2_season": "E2 Season switch", "e3_adaptive": "E3 Adaptive weights"}
rows = {}
for c, n in names.items():
    e = fc["actual"] - fc[c]
    rows[n] = {"MAE all": e.abs().mean(), "MAE winter": e[winter].abs().mean(),
               "MAE summer": e[~winter].abs().mean(), "MAE 2025-26": e[fc.index >= "2025-01-01"].abs().mean(),
               "worst miss": e.abs().max()}
print(f"Out-of-sample, {len(fc)} weeks from {fc.index.min().date()} (Bcf)")
print(pd.DataFrame(rows).T.round(1).to_string())
print(f"\nAverage adaptive weights over the last 52 weeks:\n{wts.iloc[-52:].mean().round(2).to_string()}")
full.join(fc[["e1_avg", "e2_season", "e3_adaptive"]]).to_csv(OUTPUTS / "forecasts_walkforward.csv")  # keep all years
