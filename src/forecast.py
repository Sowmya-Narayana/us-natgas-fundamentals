"""Week 3: walk-forward test of storage forecasts (Part B of the plan).

Run:  python src/forecast.py   (needs build_weekly.py and balance.py run first)
Saves outputs/forecasts_walkforward.csv and charts 09-11.

THE RULE: each week's forecast uses only what was known on the Thursday before EIA's
release. Concretely, for the storage week ending Friday t:
  - weather (NOAA) and grid generation (EIA-930) for week t: known (near real-time)
  - every storage report up to week t-1: known
  - EIA monthly data (production, exports, consumption): known only up to 3 months
    before t's month (EIA publishes it with a ~2-month lag; 3 is a safe margin)
  - every model parameter is re-fitted using only that past data

Models
  1. Benchmark: 5-year average change for the same calendar date
  2. Weather regression: change ~ HDD, HDD^2, CDD, CDD^2, season, holiday (OLS)
  3. Balance: Week 2's supply-demand balance, rebuilt each week from past data only
  3b. Balance + bias correction: model 3 + average of its last 8 known misses
  4. Gradient boosting: learns from all of the above + weather anomalies
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from config import MMBTU_PER_MCF, OUTPUTS, PROCESSED, RAW
from five_year import five_year_change

warnings.filterwarnings("ignore")
LAG = 3                      # months before EIA monthly data counts as known
TEST_START = "2021-01-01"    # first forecast week scored
GBM_REFIT_EVERY = 4          # weeks


def section(t):
    print("\n" + t + "\n" + "-" * len(t))


w = pd.read_csv(PROCESSED / "weekly.csv", parse_dates=["week_ending"], index_col="week_ending")
b2 = pd.read_csv(PROCESSED / "balance_weekly.csv", parse_dates=["week_ending"], index_col="week_ending")


def monthly(name):
    df = pd.read_csv(RAW / f"eia_{name}.csv")
    s = df.set_index(pd.PeriodIndex(df["date"], freq="M"))[name] / 1000
    return s / s.index.days_in_month


cols = ["dry_production", "imports_canada_pipeline", "exports_lng", "exports_mexico_pipeline",
        "cons_residential", "cons_commercial", "cons_industrial", "cons_power"]
m = pd.DataFrame({c: monthly(c) for c in cols})
m["res_comm"] = m["cons_residential"] + m["cons_commercial"]

gen = pd.read_csv(RAW / "eia_gas_generation_daily.csv", parse_dates=["date"]).set_index("date")["gas_gen_mwh"]
gen_m = gen.groupby(gen.index.to_period("M")).agg(["sum", "count"])
gen_m = gen_m[gen_m["count"] >= 28]["sum"]
hr_m = (m["cons_power"] * m.index.days_in_month * 1e6 * MMBTU_PER_MCF / gen_m).dropna()

dd = pd.read_csv(RAW / "noaa_degree_days_daily.csv", parse_dates=["date"]).set_index("date")
hdd_m = dd["hdd"].groupby(dd.index.to_period("M")).mean()

lvl_daily = w["storage_l48"].resample("D").interpolate("time")
month_end = lvl_daily.groupby(lvl_daily.index.to_period("M")).last()
stor_chg = month_end.diff() / month_end.index.days_in_month
other_m = (m["dry_production"] + m["imports_canada_pipeline"] - m["res_comm"] - m["cons_industrial"]
           - m["cons_power"] - m["exports_lng"] - m["exports_mexico_pipeline"] - stor_chg).dropna()

# ------------------------------------------------------------------ A. why does the balance drift?
section("A. Diagnosing the Week 2 bias")
print("'Other' (backed-out pipeline/plant fuel) by year, Bcf/d. Week 2 used one average for all years:")
print(other_m.groupby(other_m.index.year).mean().round(2).to_string())
print("If this trends, a fixed average under-counts it in later years -> model expects too much "
      "injection. Fix used below: trailing 12-month average of known months.")
pub = b2.index.to_period("M") <= m.dropna().index.max()
print(f"Week 2 bias on weeks with published monthly data: {b2.loc[pub, 'residual'].mean():+.1f} Bcf/wk; "
      f"on weeks using filled-in months: {b2.loc[~pub, 'residual'].mean():+.1f} Bcf/wk")


# ------------------------------------------------------------------ B. walk-forward balance
def est_month(series, p, known):
    """Value for month p using only months <= known: actual if known, else same month
    last year + the latest known year-on-year change."""
    if p <= known and p in series.index and not np.isnan(series.get(p, np.nan)):
        return series[p]
    yoy = series.get(known, np.nan) - series.get(known - 12, np.nan)
    base = series.get(p - 12, np.nan)
    if np.isnan(base) and p - 12 > known:
        base = est_month(series, p - 12, known)
    return base + yoy


def balance_forecast(t):
    known = t.to_period("M") - LAG
    days = pd.date_range(t - pd.Timedelta(days=6), t)
    # heat rate and "other": trailing 12 known months
    hr = hr_m[(hr_m.index <= known) & (hr_m.index > known - 12)].mean()
    oth = other_m[(other_m.index <= known) & (other_m.index > known - 12)].mean()
    # res/comm weather fit on known months only
    f = pd.concat([m["res_comm"], hdd_m.rename("h")], axis=1).dropna()
    f = f[(f.index <= known) & (f.index.year >= 2015)]
    X = np.column_stack([np.ones(len(f)), f["h"], f["h"] ** 2])
    c, *_ = np.linalg.lstsq(X, f["res_comm"], rcond=None)
    h = dd["hdd"].reindex(days)
    rescomm = (c[0] + c[1] * h + c[2] * h ** 2).mean()
    flows = {}
    for col in ["dry_production", "imports_canada_pipeline", "exports_lng",
                "exports_mexico_pipeline", "cons_industrial"]:
        flows[col] = np.mean([est_month(m[col], d.to_period("M"), known) for d in days])
    g = gen.reindex(days).mean()
    power = g * hr / MMBTU_PER_MCF / 1e6
    supply = flows["dry_production"] + flows["imports_canada_pipeline"]
    demand = (rescomm + flows["cons_industrial"] + power + flows["exports_lng"]
              + flows["exports_mexico_pipeline"] + oth)
    return 7 * (supply - demand), power


section("B. Walk-forward: building every forecast from past data only")
weeks = w.index[(w.index >= "2019-02-01") & w["storage_change"].notna()]
rows = []
for t in weeks:
    bal, pw = balance_forecast(t)
    rows.append((t, bal, pw))
fc = pd.DataFrame(rows, columns=["week_ending", "m3_balance", "power_burn_rt"]).set_index("week_ending")
fc["actual"] = w["storage_change"]
fc["m1_benchmark"] = five_year_change(w["storage_l48"]).reindex(fc.index)
# 3b: add the average of the last 8 known misses (only weeks before t)
miss3 = fc["actual"] - fc["m3_balance"]
fc["m3b_balance_bc"] = fc["m3_balance"] + miss3.shift(1).rolling(8, min_periods=4).mean()
print(f"Built balance forecasts for {len(fc)} weeks ({fc.index.min().date()} to {fc.index.max().date()})")

# model 2: weather regression, re-fitted each week on past weeks (from 2015)
doy = 2 * np.pi * w.index.dayofyear / 365.25
feat2 = pd.DataFrame({"const": 1.0, "hdd": w["hdd"], "hdd2": w["hdd"] ** 2, "cdd": w["cdd"],
                      "cdd2": w["cdd"] ** 2, "sin": np.sin(doy), "cos": np.cos(doy),
                      "hol": w["holiday_week"]}, index=w.index)
y = w["storage_change"]
m2 = {}
for t in fc.index:
    tr = feat2.index < t
    ok = tr & y.notna() & feat2.notna().all(axis=1)
    beta, *_ = np.linalg.lstsq(feat2[ok].values, y[ok].values, rcond=None)
    m2[t] = feat2.loc[t].values @ beta
fc["m2_weather"] = pd.Series(m2)

# model 4: gradient boosting on everything known at the time
feat4 = pd.DataFrame({
    "m3_balance": fc["m3_balance"], "m2_weather": fc["m2_weather"], "m1_benchmark": fc["m1_benchmark"],
    "power_burn_rt": fc["power_burn_rt"], "hdd": w["hdd"], "cdd": w["cdd"],
    "hdd_anom": w["hdd_anom"], "cdd_anom": w["cdd_anom"], "holiday": w["holiday_week"],
    "last_miss_m3": miss3.shift(1), "sin": np.sin(doy), "cos": np.cos(doy)}).reindex(fc.index)
m4, model, last_fit = {}, None, None
test_weeks = fc.index[fc.index >= TEST_START]
for i, t in enumerate(test_weeks):
    if model is None or i % GBM_REFIT_EVERY == 0:
        tr = (feat4.index < t) & fc["actual"].notna()
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                              min_samples_leaf=10, random_state=0)
        model.fit(feat4[tr], fc["actual"][tr])
    m4[t] = model.predict(feat4.loc[[t]])[0]
fc["m4_gbm"] = pd.Series(m4)
fc.to_csv(OUTPUTS / "forecasts_walkforward.csv")

# ------------------------------------------------------------------ C. scoring
section(f"C. Out-of-sample results, weeks from {TEST_START}")
names = {"m1_benchmark": "1 Benchmark (5-yr avg)", "m2_weather": "2 Weather regression",
         "m3_balance": "3 Balance", "m3b_balance_bc": "3b Balance + bias fix",
         "m4_gbm": "4 Gradient boosting"}
te = fc.loc[test_weeks].dropna(subset=list(names))
win = te.index.month.isin([11, 12, 1, 2, 3])
res = {}
for c, n in names.items():
    e = te["actual"] - te[c]
    res[n] = {"MAE all": e.abs().mean(), "MAE winter": e[win].abs().mean(),
              "MAE summer": e[~win].abs().mean(), "bias": e.mean(),
              "beats benchmark %": (e.abs() < (te["actual"] - te["m1_benchmark"]).abs()).mean() * 100}
score = pd.DataFrame(res).T
print(f"{len(te)} weeks scored (MAE in Bcf; bias = average of actual - forecast)")
print(score.round(1).to_string())
best = score["MAE all"].idxmin()
print(f"\nBest overall: {best}. Improvement vs benchmark: "
      f"{1 - score.loc[best, 'MAE all'] / score.loc[names['m1_benchmark'], 'MAE all']:.0%}")

by_year = pd.DataFrame({n: (te["actual"] - te[c]).abs().groupby(te.index.year).mean() for c, n in names.items()})
print("\nMAE by year:")
print(by_year.round(1).to_string())

# feature importance for the last gradient-boosting fit
pi = permutation_importance(model, feat4.loc[test_weeks[-52:]], fc.loc[test_weeks[-52:], "actual"],
                            n_repeats=10, random_state=0, scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=feat4.columns).sort_values(ascending=False)
print("\nGradient boosting: how much MAE rises (Bcf) when each input is scrambled (last 52 weeks):")
print(imp.round(1).to_string())

# ------------------------------------------------------------------ charts
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(score))
ax.bar(x - 0.2, score["MAE winter"], 0.4, label="Winter (Nov-Mar)")
ax.bar(x + 0.2, score["MAE summer"], 0.4, label="Summer (Apr-Oct)")
ax.set_xticks(x); ax.set_xticklabels(score.index, rotation=15, fontsize=8)
ax.set_ylabel("Average miss (Bcf)"); ax.legend()
ax.set_title(f"Walk-forward forecast error by model ({te.index.min().year}-{te.index.max().year})")
fig.tight_layout(); fig.savefig(OUTPUTS / "09_model_mae.png", dpi=150)

recent = te.index >= te.index.max() - pd.Timedelta(days=2 * 365)
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(te.index[recent], te["actual"][recent], lw=2.2, label="EIA actual", color="black")
ax.plot(te.index[recent], te["m1_benchmark"][recent], lw=1, ls="--", label="1 Benchmark")
ax.plot(te.index[recent], te["m3b_balance_bc"][recent], lw=1.3, label="3b Balance + bias fix")
ax.plot(te.index[recent], te["m4_gbm"][recent], lw=1.3, label="4 Gradient boosting")
ax.axhline(0, color="grey", lw=0.5); ax.set_ylabel("Bcf/week"); ax.legend(fontsize=8)
ax.set_title("Walk-forward forecasts vs actual (last 2 years)")
fig.tight_layout(); fig.savefig(OUTPUTS / "10_forecasts_vs_actual.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
imp.iloc[::-1].plot.barh(ax=ax)
ax.set_xlabel("Increase in MAE when input is scrambled (Bcf)")
ax.set_title("What the gradient-boosting model relies on")
fig.tight_layout(); fig.savefig(OUTPUTS / "11_gbm_importance.png", dpi=150)
print(f"\nCharts saved in {OUTPUTS}")
