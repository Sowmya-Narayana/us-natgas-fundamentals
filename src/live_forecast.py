"""Week 5: this week's live forecast with the ridge model (regional weather).

Run:  python src/live_forecast.py   (after forecast_v2.py, which caches the data it needs)
Forecasts the storage week that has ended but not yet been reported, and logs it to
outputs/live_forecasts.csv so the track record builds up week by week.

Uncertainty range: the 10th-90th percentile of the ridge model's own walk-forward misses over
the last 104 weeks, added to the forecast. So "80% range" means: in the last two years,
8 out of 10 weeks the actual landed inside a band this wide.
"""
from datetime import date, datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import OUTPUTS, RAW
from five_year import five_year_change, five_year_level

WEEK = "W-FRI"
HALF_LIFE_YEARS = 3
DIV = ["new_england", "mid_atlantic", "e_n_central", "w_n_central", "s_atlantic",
       "e_s_central", "w_s_central", "mountain", "pacific"]

hdd_d = pd.read_csv(RAW / "noaa_regional_heating.csv", parse_dates=["date"], index_col="date")
cdd_d = pd.read_csv(RAW / "noaa_regional_cooling.csv", parse_dates=["date"], index_col="date")
stor = pd.read_csv(RAW / "eia_storage_l48_long.csv", parse_dates=["date"], index_col="date")["storage"]
stor = stor.resample(WEEK).last()

last_reported = stor.dropna().index.max()
target = last_reported + pd.Timedelta(days=7)          # the week to forecast
weather_end = min(hdd_d.index.max(), cdd_d.index.max())
days_have = (min(weather_end, target) - (target - pd.Timedelta(days=6))).days + 1
if days_have < 7:
    raise SystemExit(f"Weather data only runs to {weather_end.date()}; need through {target.date()}. "
                     f"Re-run after NOAA updates (usually a day or two).")

idx = pd.date_range(stor.index.min(), target, freq=WEEK)
w = pd.DataFrame({"storage": stor.reindex(idx)})
w["change"] = w["storage"].diff()
for name, src in [("hdd", hdd_d), ("cdd", cdd_d)]:
    wk = src.resample(WEEK).sum(min_count=6).reindex(idx)
    for c in DIV:
        w[f"{name}_{c}"] = wk[c]
    w[name] = wk["conus"]
    nat = src["conus"]
    nat = nat[~((nat.index.month == 2) & (nat.index.day == 29))]
    wide = nat.groupby([nat.index.year, nat.index.strftime("%m-%d")]).first().unstack()
    normal = wide.shift(1).rolling(10, min_periods=8).mean()
    nd = pd.Series([normal.at[y, m] if y in normal.index else np.nan
                    for y, m in zip(nat.index.year, nat.index.strftime("%m-%d"))], index=nat.index)
    w[f"{name}_anom"] = (nat - nd).resample(WEEK).sum(min_count=6).reindex(idx)
w["holiday"] = [int(any(((d.month, d.day) in [(12, 25), (1, 1), (7, 4)]) or
                        (d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28)
                        for d in pd.date_range(t - pd.Timedelta(days=6), t))) for t in w.index]
doy = 2 * np.pi * w.index.dayofyear / 365.25
w["sin"], w["cos"], w["sin2"], w["cos2"] = np.sin(doy), np.cos(doy), np.sin(2 * doy), np.cos(2 * doy)
w["hdd2"], w["cdd2"] = w["hdd"] ** 2, w["cdd"] ** 2
w["trend"] = (w.index - pd.Timestamp("2010-01-01")).days / 365.25
w["hdd_lag1"], w["cdd_lag1"] = w["hdd"].shift(1), w["cdd"].shift(1)
w["change_lag1"] = w["change"].shift(1)
fy = five_year_level(w["storage"].dropna())["avg"].reindex(idx)
w["fullness_lag1"] = ((w["storage"] / fy - 1).shift(1) * 100).fillna(0)
w = w[w.index >= "2010-01-01"]

cols = ([f"hdd_{c}" for c in DIV] + [f"cdd_{c}" for c in DIV] +
        ["hdd2", "cdd2", "hdd_anom", "cdd_anom", "hdd_lag1", "cdd_lag1", "change_lag1",
         "fullness_lag1", "holiday", "sin", "cos", "sin2", "cos2", "trend"])
tr = w.dropna(subset=cols + ["change"])
tr = tr[tr.index < target]
wts = 0.5 ** (((target - tr.index).days / 365.25) / HALF_LIFE_YEARS)
model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
model.fit(tr[cols], tr["change"], ridgecv__sample_weight=wts)
point = float(model.predict(w.loc[[target], cols])[0])

hist = pd.read_csv(OUTPUTS / "forecasts_v2.csv", parse_dates=[0], index_col=0)
err = (hist["change"] - hist["r_ridge"]).dropna().iloc[-104:]
lo, hi = point + err.quantile(0.10), point + err.quantile(0.90)

bench = five_year_change(pd.concat([stor.dropna(), pd.Series([np.nan], index=[target])]).interpolate())
start = stor.loc[last_reported]
five_avg = five_year_level(stor.dropna())["avg"]
print(f"LIVE FORECAST - storage week ending Friday {target.date()} "
      f"(EIA release Thursday {(target + pd.Timedelta(days=6)).date()})")
print(f"  Ridge model (regional weather): {point:+.0f} Bcf")
print(f"  80% range (from the model's last 104 misses): {lo:+.0f} to {hi:+.0f} Bcf")
print(f"  5-year average change for this week: {bench.get(target, np.nan):+.0f} Bcf")
print(f"  Implied storage: {start:.0f} -> {start + point:.0f} Bcf")
print(f"\nWhat's driving it:")
print(f"  National HDD this week: {w.loc[target, 'hdd']:.0f}  (anomaly vs 10-yr normal: {w.loc[target, 'hdd_anom']:+.0f})")
print(f"  Last week: HDD {w.loc[target, 'hdd_lag1']:.0f}, storage change {w.loc[target, 'change_lag1']:+.0f} Bcf")
top = w.loc[target, [f"hdd_{c}" for c in DIV]].sort_values(ascending=False)
print(f"  Coldest regions this week (HDD): " + ", ".join(f"{k[4:]} {v:.0f}" for k, v in top.head(3).items()))
print(f"  Holiday in week: {'yes' if w.loc[target, 'holiday'] else 'no'}")

log = OUTPUTS / "live_forecasts.csv"
row = pd.DataFrame([{"made_on": datetime.now().strftime("%Y-%m-%d %H:%M"), "week_ending": target.date(),
                     "release": (target + pd.Timedelta(days=6)).date(), "forecast": round(point),
                     "low_80": round(lo), "high_80": round(hi), "consensus": None, "actual": None}])
old = pd.read_csv(log) if log.exists() else pd.DataFrame()
old = old[old.get("week_ending", pd.Series(dtype=str)).astype(str) != str(target.date())] if len(old) else old
pd.concat([old, row]).to_csv(log, index=False)
print(f"\nLogged to {log}. After Thursday's release, fill in 'consensus' and 'actual' to score it.")
