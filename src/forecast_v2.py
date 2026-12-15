"""Week 3c: a more accurate storage forecast with more data.

Run:  python src/forecast_v2.py   (after ensemble.py and consensus_study.py)

What's new vs forecast.py, and why
  1. Regional weather: heating/cooling degree days for the 9 US census divisions, not one
     national number. A cold week in the Midwest/Northeast (gas-heated homes) pulls far more
     gas than a cold week in the South.
  2. More history: storage back to 2010 (where EIA's weekly series starts) and weather back to 2000, so the weather models train
     on ~60% more weeks (forecasts are still scored from 2021, same as before).
  3. Memory: last week's weather, last week's storage change, last week's model miss, and how
     full storage was (vs its 5-year average).
  4. Recency weighting: recent years count more in training (half-life 3 years), because the
     market keeps changing (LNG exports, production growth).
  5. Models: ridge regression (handles many correlated weather inputs without overfitting) and
     a gradient-boosting model with the new features, combined with the earlier models.
  6. Consensus blend: consensus + k x (our forecast - consensus), with k re-estimated each week
     from past weeks only. This tests whether our signal improves on the market's own forecast.

Same rule as before: each forecast uses only information available before that week's release.
"""
import os
import time
import warnings
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import EIA_API_KEY, OUTPUTS, PROCESSED, RAW, ROOT
from five_year import five_year_change, five_year_level

warnings.filterwarnings("ignore")
WEEK = "W-FRI"
TEST_START = "2021-01-01"
HALF_LIFE_YEARS = 3
DIVISIONS = {1: "new_england", 2: "mid_atlantic", 3: "e_n_central", 4: "w_n_central",
             5: "s_atlantic", 6: "e_s_central", 7: "w_s_central", 8: "mountain", 9: "pacific"}
URL = "https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/{y}/Population.{k}.txt"


def section(t):
    print("\n" + t + "\n" + "-" * len(t))


# ------------------------------------------------------------------ data (cached after first run)
def pull_regional(kind):
    path = RAW / f"noaa_regional_{kind.lower()}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"], index_col="date")
    frames = []
    for y in range(2000, date.today().year + 1):
        r = requests.get(URL.format(y=y, k=kind), timeout=60)
        if r.status_code != 200:
            continue
        lines = [l.strip() for l in r.text.splitlines() if "|" in l]
        head = next(l for l in lines if l.lower().startswith("region")).split("|")
        rows = {l.split("|")[0]: l.split("|")[1:] for l in lines[1:]}
        df = pd.DataFrame({k: pd.to_numeric(v, errors="coerce") for k, v in rows.items()},
                          index=pd.to_datetime(head[1:], format="%Y%m%d", errors="coerce"))
        frames.append(df[df.index.notna()])
    out = pd.concat(frames).sort_index()
    out.columns = [DIVISIONS.get(int(c), c) if c.isdigit() else c.lower() for c in out.columns]
    out.index.name = "date"
    out.to_csv(path)
    return out


def pull_long_storage():
    path = RAW / "eia_storage_l48_long.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"], index_col="date")["storage"]
    r = requests.get("https://api.eia.gov/v2/seriesid/NG.NW2_EPG0_SWO_R48_BCF.W",
                     params={"api_key": EIA_API_KEY}, timeout=60).json()
    df = pd.DataFrame(r["response"]["data"])[["period", "value"]]
    s = pd.Series(pd.to_numeric(df["value"]).values, index=pd.to_datetime(df["period"]), name="storage")
    s = s.sort_index()
    s[s.index >= "2005-01-01"].rename_axis("date").to_csv(path)
    return s


section("Data")
hdd_d, cdd_d = pull_regional("Heating"), pull_regional("Cooling")
stor = pull_long_storage().resample(WEEK).last()
print(f"Regional degree days: {hdd_d.index.min().date()} to {hdd_d.index.max().date()}, "
      f"{len(DIVISIONS)} divisions + national")
print(f"Storage history: {stor.index.min().date()} to {stor.index.max().date()} ({len(stor)} weeks)")

w = pd.DataFrame({"storage": stor})
w["change"] = w["storage"].diff()
for name, src in [("hdd", hdd_d), ("cdd", cdd_d)]:
    wk = src.resample(WEEK).sum(min_count=6)
    for c in DIVISIONS.values():
        w[f"{name}_{c}"] = wk[c]
    w[name] = wk["conus"]
    # normal = same calendar week over previous 10 years (national)
    nat = src["conus"]
    nat = nat[~((nat.index.month == 2) & (nat.index.day == 29))]
    wide = nat.groupby([nat.index.year, nat.index.strftime("%m-%d")]).first().unstack()
    normal = wide.shift(1).rolling(10, min_periods=8).mean()
    nd = pd.Series([normal.at[y, m] if y in normal.index else np.nan
                    for y, m in zip(nat.index.year, nat.index.strftime("%m-%d"))], index=nat.index)
    w[f"{name}_anom"] = (nat - nd).resample(WEEK).sum(min_count=6)
w = w[w.index >= "2005-01-01"]

old = pd.read_csv(PROCESSED / "weekly.csv", parse_dates=["week_ending"], index_col="week_ending")
fc = pd.read_csv(OUTPUTS / "forecasts_walkforward.csv", parse_dates=["week_ending"], index_col="week_ending")
w["holiday"] = [int(any(((d.month, d.day) in [(12, 25), (1, 1), (7, 4)]) or
                        (d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28)
                        for d in pd.date_range(t - pd.Timedelta(days=6), t))) for t in w.index]
doy = 2 * np.pi * w.index.dayofyear / 365.25
w["sin"], w["cos"] = np.sin(doy), np.cos(doy)
w["sin2"], w["cos2"] = np.sin(2 * doy), np.cos(2 * doy)
w["hdd2"], w["cdd2"] = w["hdd"] ** 2, w["cdd"] ** 2
w["trend"] = (w.index - pd.Timestamp("2010-01-01")).days / 365.25
# memory (all known before the release): last week's values
w["hdd_lag1"], w["cdd_lag1"] = w["hdd"].shift(1), w["cdd"].shift(1)
w["change_lag1"] = w["change"].shift(1)
fy = five_year_level(w["storage"])["avg"]
w["fullness_lag1"] = (w["storage"] / fy - 1).shift(1) * 100
# EIA's weekly series starts in 2010, so the 5-year average (and fullness) only exists from 2015.
# Earlier weeks are treated as "normal" (0%) so 2010-14 can still teach the weather effects.
w["fullness_lag1"] = w["fullness_lag1"].fillna(0)
w["benchmark"] = five_year_change(w["storage"])
# from earlier stages (2019+ only; NaN before, which the boosting model handles)
w["m3_balance"] = fc["m3_balance"].reindex(w.index)
w["power_burn_rt"] = fc["power_burn_rt"].reindex(w.index)
w = w[w.index >= "2010-01-01"]   # training window starts 2010 (earlier years only feed 5-yr stats)

region_cols = [f"hdd_{c}" for c in DIVISIONS.values()] + [f"cdd_{c}" for c in DIVISIONS.values()]
ridge_cols = region_cols + ["hdd2", "cdd2", "hdd_anom", "cdd_anom", "hdd_lag1", "cdd_lag1",
                            "change_lag1", "fullness_lag1", "holiday", "sin", "cos", "sin2", "cos2", "trend"]
gbm_cols = ridge_cols + ["benchmark", "m3_balance", "power_burn_rt", "ridge_lag_miss"]


def weights(idx, t):
    age = (t - idx).days / 365.25
    return 0.5 ** (age / HALF_LIFE_YEARS)


# ------------------------------------------------------------------ walk-forward
section("Walk-forward (training from 2010, scoring from 2021)")
ok = w.dropna(subset=ridge_cols + ["change"])
test = ok.index[ok.index >= TEST_START]
pred_r = {}
for t in ok.index[ok.index >= "2015-01-01"]:
    tr = ok[ok.index < t]
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    m.fit(tr[ridge_cols], tr["change"], ridgecv__sample_weight=weights(tr.index, t))
    pred_r[t] = m.predict(ok.loc[[t], ridge_cols])[0]
w["r_ridge"] = pd.Series(pred_r)
w["ridge_lag_miss"] = (w["change"] - w["r_ridge"]).shift(1)
print(f"Ridge: last fit chose regularisation alpha = {m[-1].alpha_:.2f}")

ok2 = w.dropna(subset=["change", "r_ridge"])
pred_g, model = {}, None
for i, t in enumerate(test):
    if model is None or i % 4 == 0:
        tr = ok2[ok2.index < t]
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.03, max_depth=4,
                                              min_samples_leaf=15, l2_regularization=1.0, random_state=0)
        model.fit(tr[gbm_cols], tr["change"], sample_weight=weights(tr.index, t))
    pred_g[t] = model.predict(w.loc[[t], gbm_cols])[0]
w["g_gbm2"] = pd.Series(pred_g)

# combine new and old models, weights from past 26-week accuracy
w["e3_old"] = fc["e3_adaptive"].reindex(w.index)
cands = ["r_ridge", "g_gbm2", "e3_old"]
pm = {c: (w["change"] - w[c]).abs().shift(1).rolling(26, min_periods=8).mean() for c in cands}
wt = pd.DataFrame({c: 1 / pm[c] for c in cands})
wt = wt.div(wt.sum(axis=1), axis=0)
w["e4_combined"] = sum(wt[c].fillna(1 / 3) * w[c] for c in cands)

# ------------------------------------------------------------------ consensus blend
cons = pd.read_csv(ROOT / "data" / "consensus_investing.csv", parse_dates=["release_date"])
x = cons["release_date"] - pd.Timedelta(days=5)
cons["week_ending"] = x - pd.to_timedelta((x.dt.weekday - 4) % 7, unit="D")
cons = cons.drop_duplicates("week_ending").set_index("week_ending")
cons = cons[(cons["actual"] - cons["consensus"]).abs() <= 100]
w["consensus"] = cons["consensus"].reindex(w.index)
w["first_print"] = cons["actual"].reindex(w.index)
gap = w["e4_combined"] - w["consensus"]
miss = w["first_print"] - w["consensus"]
k = {}
for t in w.index[w["consensus"].notna() & w["e4_combined"].notna()]:
    past = pd.DataFrame({"g": gap, "m": miss})[w.index < t].dropna()
    if len(past) >= 52:
        k[t] = np.clip((past["g"] * past["m"]).sum() / (past["g"] ** 2).sum(), 0, 1)
w["k"] = pd.Series(k)
w["blend"] = w["consensus"] + w["k"] * gap

# ------------------------------------------------------------------ scoring
section(f"Results, out-of-sample from {TEST_START} (MAE in Bcf)")
sc = w.loc[w.index >= TEST_START].dropna(subset=["change", "benchmark", "e3_old", "r_ridge", "g_gbm2", "e4_combined"])
win = sc.index.month.isin([11, 12, 1, 2, 3])
names = {"benchmark": "Benchmark (5-yr avg)", "e3_old": "Previous best (E3)", "r_ridge": "New: ridge, regional weather",
         "g_gbm2": "New: gradient boosting v2", "e4_combined": "New: combined (E4)"}
rows = {}
for c, n in names.items():
    e = sc["change"] - sc[c]
    rows[n] = {"all": e.abs().mean(), "winter": e[win].abs().mean(), "summer": e[~win].abs().mean(),
               "2025-26": e[sc.index >= "2025-01-01"].abs().mean(), "worst": e.abs().max()}
res = pd.DataFrame(rows).T
print(f"{len(sc)} weeks")
print(res.round(1).to_string())
print(f"Improvement of E4 over previous best: "
      f"{1 - res.loc[names['e4_combined'], 'all'] / res.loc[names['e3_old'], 'all']:.0%}")

cb = w.dropna(subset=["blend", "consensus", "first_print"])
cb = cb[cb.index >= TEST_START]
e_c, e_b = cb["first_print"] - cb["consensus"], cb["first_print"] - cb["blend"]
e_o = cb["first_print"] - cb["e4_combined"]
print(f"\nVs the market consensus ({len(cb)} weeks, scored on the first-print number the market saw):")
print(f"  Consensus alone         MAE {e_c.abs().mean():.2f} Bcf")
print(f"  Our model (E4) alone    MAE {e_o.abs().mean():.2f} Bcf")
print(f"  Consensus + k x (ours - consensus)  MAE {e_b.abs().mean():.2f} Bcf   "
      f"(k averaged {cb['k'].mean():.2f}, latest {cb['k'].iloc[-1]:.2f})")
print(f"  Blend beat consensus in {(e_b.abs() < e_c.abs()).mean():.0%} of weeks; "
      f"tied/worse in the rest")

imp = pd.Series(np.abs(m[-1].coef_), index=ridge_cols).sort_values(ascending=False)
print("\nRidge: biggest inputs (size of standardised coefficient, latest fit):")
print(imp.head(10).round(1).to_string())

w.to_csv(OUTPUTS / "forecasts_v2.csv")
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(res))
ax.bar(x - 0.2, res["winter"], 0.4, label="Winter"); ax.bar(x + 0.2, res["summer"], 0.4, label="Summer")
ax.set_xticks(x); ax.set_xticklabels(res.index, rotation=15, fontsize=7)
ax.set_ylabel("Average miss (Bcf)"); ax.legend(); ax.set_title("Forecast error: before vs after adding data")
fig.tight_layout(); fig.savefig(OUTPUTS / "16_v2_mae.png", dpi=150)
print(f"\nSaved outputs/forecasts_v2.csv and 16_v2_mae.png")
