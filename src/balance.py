"""Week 2: the weekly supply-demand balance (Part A of the plan).

Run:  python src/balance.py
Saves data/processed/balance_weekly.csv and charts 05-08 in outputs/.

The identity every gas analyst keeps:

  storage change (Bcf/week) = 7 x [ production + Canada imports
                                    - res/comm - industrial - power burn
                                    - LNG exports - Mexico exports - other ]

All flows are Bcf/d. "Other" is gas used by pipelines and processing plants plus
statistical noise; we estimate it from history (step 4).

Steps
  1. Heat rate: calibrate grid generation -> gas burned, using EIA's monthly power-sector use
  2. Res/comm: fit monthly heating demand on degree days, apply to weekly weather
  3. Monthly series that EIA hasn't published yet: fill with same month last year + latest
     year-on-year change (a simple, stated assumption)
  4. "Other": the average monthly gap in the identity, by calendar month
  5. Weekly balance vs actual storage change, and the residual
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import MMBTU_PER_MCF, OUTPUTS, PROCESSED, RAW
from five_year import five_year_change

WEEK = "W-FRI"
w = pd.read_csv(PROCESSED / "weekly.csv", parse_dates=["week_ending"], index_col="week_ending")


def monthly(name):
    df = pd.read_csv(RAW / f"eia_{name}.csv")
    s = df.set_index(pd.PeriodIndex(df["date"], freq="M"))[name] / 1000  # MMcf -> Bcf
    return s / s.index.days_in_month                                    # Bcf/d


def section(t):
    print("\n" + t + "\n" + "-" * len(t))


m = pd.DataFrame({n: monthly(n) for n in [
    "dry_production", "imports_canada_pipeline", "exports_lng", "exports_mexico_pipeline",
    "cons_residential", "cons_commercial", "cons_industrial", "cons_power"]})
m["res_comm"] = m["cons_residential"] + m["cons_commercial"]
last_month = m.dropna().index.max()

# ------------------------------------------------------------------ 1. heat rate
section("1. Heat rate calibration (grid MWh -> gas burned)")
gen = pd.read_csv(RAW / "eia_gas_generation_daily.csv", parse_dates=["date"]).set_index("date")["gas_gen_mwh"]
gen_m = gen.groupby(gen.index.to_period("M")).agg(["sum", "count"])
gen_m = gen_m[gen_m["count"] >= 28]["sum"]                     # full months only
both = pd.concat([m["cons_power"], gen_m.rename("mwh")], axis=1).dropna()
days = both.index.days_in_month
# gas burned in MMBtu = Bcf/d x days x 1e6 Mcf/Bcf x 1.037 MMBtu/Mcf
both["heat_rate"] = both["cons_power"] * days * 1e6 * MMBTU_PER_MCF / both["mwh"]
print(f"Implied heat rate, MMBtu per MWh (lower = more efficient plants):")
print(both["heat_rate"].groupby(both.index.year).mean().round(2).to_string())
hr_recent = both["heat_rate"].iloc[-12:].mean()
print(f"Using the last 12 months' average for weeks without a monthly figure: {hr_recent:.2f}")
print("Note: EIA's power-sector use also covers plants not in the hourly grid data, so this "
      "'heat rate' is a scaling factor as much as a physical efficiency.")

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(both.index.to_timestamp(), both["heat_rate"], marker=".")
ax.set_ylabel("MMBtu per MWh")
ax.set_title("Implied gas heat rate: EIA power-sector gas use / grid gas-fired generation")
fig.tight_layout()
fig.savefig(OUTPUTS / "05_heat_rate.png", dpi=150)

# weekly power burn: weekly generation x that month's heat rate (or the recent average)
gen_w = gen.resample(WEEK).mean()                                         # MWh/day
hr_daily = both["heat_rate"].reindex(pd.period_range(both.index.min(), gen.index.max().to_period("M"), freq="M"))
hr_daily = hr_daily.fillna(hr_recent)
hr_w = pd.Series(hr_daily.loc[gen_w.index.to_period("M")].values, index=gen_w.index)
power_w = gen_w * hr_w / MMBTU_PER_MCF / 1e6                              # Bcf/d

# ------------------------------------------------------------------ 2. res/comm vs weather
section("2. Residential + commercial demand vs weather (monthly)")
dd = pd.read_csv(RAW / "noaa_degree_days_daily.csv", parse_dates=["date"]).set_index("date")
hdd_m = dd["hdd"].groupby(dd.index.to_period("M")).mean()                 # average HDD per day
fit = pd.concat([m["res_comm"], hdd_m.rename("hdd")], axis=1).dropna()
fit = fit[fit.index.year >= 2015]
X = np.column_stack([np.ones(len(fit)), fit["hdd"], fit["hdd"] ** 2])
coef, *_ = np.linalg.lstsq(X, fit["res_comm"], rcond=None)
pred = X @ coef
r2 = 1 - ((fit["res_comm"] - pred) ** 2).sum() / ((fit["res_comm"] - fit["res_comm"].mean()) ** 2).sum()
print(f"res/comm (Bcf/d) = {coef[0]:.1f} + {coef[1]:.2f} x HDD/day + {coef[2]:.4f} x (HDD/day)^2   R^2 = {r2:.3f}")
print(f"Reading: at 0 HDD (summer) homes and offices still use ~{coef[0]:.0f} Bcf/d (water heating, "
      f"cooking). At 30 HDD/day (a cold January day) the formula gives "
      f"{coef[0] + 30 * coef[1] + 900 * coef[2]:.0f} Bcf/d.")
print("The squared term lets demand bend: in extreme cold, each extra degree adds a different amount.")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(fit["hdd"], fit["res_comm"], s=14)
xs = np.linspace(0, fit["hdd"].max(), 50)
ax.plot(xs, coef[0] + coef[1] * xs + coef[2] * xs ** 2, color="black")
ax.set_xlabel("Average heating degree days per day (month)")
ax.set_ylabel("Residential + commercial demand (Bcf/d)")
ax.set_title(f"Heating demand follows the weather (R² = {r2:.2f})")
fig.tight_layout()
fig.savefig(OUTPUTS / "06_rescomm_vs_hdd.png", dpi=150)

hdd_w = dd["hdd"].resample(WEEK).mean()
rescomm_w = coef[0] + coef[1] * hdd_w + coef[2] * hdd_w ** 2

# ------------------------------------------------------------------ 3. fill unpublished months
section("3. Filling months EIA hasn't published yet")
months = pd.period_range(m.index.min(), w.index.max().to_period("M"), freq="M")
mf = m.reindex(months)
for col in ["dry_production", "imports_canada_pipeline", "exports_lng", "exports_mexico_pipeline", "cons_industrial"]:
    yoy = mf.loc[last_month, col] - mf.loc[last_month - 12, col]
    for p in months[months > last_month]:
        mf.loc[p, col] = mf.loc[p - 12, col] + yoy
print(f"Last published month: {last_month}. Months after that use 'same month last year + "
      f"the latest year-on-year change'. This is an assumption, stated openly.")


def to_weekly(series):
    daysx = pd.date_range(series.index.min().start_time, series.index.max().end_time.normalize(), freq="D")
    s = pd.Series(series.loc[daysx.to_period("M")].values, index=daysx)
    return s.resample(WEEK).mean()


# ------------------------------------------------------------------ 4. "other"
section("4. 'Other' (pipeline/plant fuel and statistical gap), from the monthly identity")
lvl_daily = w["storage_l48"].resample("D").interpolate("time")
month_end = lvl_daily.groupby(lvl_daily.index.to_period("M")).last()
stor_chg_bcfd = month_end.diff() / month_end.index.days_in_month
ident = (m["dry_production"] + m["imports_canada_pipeline"] - m["res_comm"] - m["cons_industrial"]
         - m["cons_power"] - m["exports_lng"] - m["exports_mexico_pipeline"])
other = (ident - stor_chg_bcfd).dropna()
other_by_month = other.groupby(other.index.month).mean()
print("Average 'other' by calendar month (Bcf/d):")
print(other_by_month.round(1).to_string())
print("Pipelines burn gas to run compressors, and processing plants use some too; EIA "
      "reports these separately. We back them out as the gap in the identity.")

# ------------------------------------------------------------------ 5. weekly balance
section("5. Weekly balance vs EIA's actual storage change")
b = pd.DataFrame({
    "production": to_weekly(mf["dry_production"]),
    "canada_imports": to_weekly(mf["imports_canada_pipeline"]),
    "res_comm": rescomm_w,
    "industrial": to_weekly(mf["cons_industrial"]),
    "power_burn": power_w,
    "lng_exports": to_weekly(mf["exports_lng"]),
    "mexico_exports": to_weekly(mf["exports_mexico_pipeline"]),
}).reindex(w.index)
b["other"] = [other_by_month.get(d.month, np.nan) for d in b.index]
b["supply"] = b["production"] + b["canada_imports"]
b["demand"] = b[["res_comm", "industrial", "power_burn", "lng_exports", "mexico_exports", "other"]].sum(axis=1, min_count=6)
b["implied_change"] = 7 * (b["supply"] - b["demand"])
b["actual_change"] = w["storage_change"]
b["residual"] = b["actual_change"] - b["implied_change"]
b["benchmark_change"] = five_year_change(w["storage_l48"])
b.to_csv(PROCESSED / "balance_weekly.csv")

ok = b.dropna(subset=["implied_change", "actual_change", "benchmark_change"])
win = ok.index.month.isin([11, 12, 1, 2, 3])
mae = lambda e: e.abs().mean()
print(f"Weeks with every piece available: {len(ok)} ({ok.index.min().date()} to {ok.index.max().date()})")
print(f"{'':28}{'all':>8}{'winter':>8}{'summer':>8}")
print(f"{'Balance model MAE (Bcf)':28}{mae(ok['residual']):8.1f}{mae(ok['residual'][win]):8.1f}{mae(ok['residual'][~win]):8.1f}")
be = ok["actual_change"] - ok["benchmark_change"]
print(f"{'5-yr average benchmark MAE':28}{mae(be):8.1f}{mae(be[win]):8.1f}{mae(be[~win]):8.1f}")
print(f"Average residual (bias): {ok['residual'].mean():+.1f} Bcf/week  (+ = more gas went in than the balance says)")
print("Note: this is an in-sample fit (the weather model saw all years). Week 3 tests it properly, "
      "walking forward through time.")

yr = ok["residual"].groupby(ok.index.year).agg(["mean", lambda e: e.abs().mean()])
yr.columns = ["bias", "MAE"]
print("\nResidual by year (a drifting bias points to a component that's systematically off):")
print(yr.round(1).to_string())

# charts
recent = b.index >= b.index.max() - pd.Timedelta(days=3 * 365)
r = b[recent]
fig, ax = plt.subplots(figsize=(11, 4.5))
dem_cols = ["res_comm", "power_burn", "industrial", "lng_exports", "mexico_exports", "other"]
ax.stackplot(r.index, [r[c] for c in dem_cols], labels=[c.replace("_", " ") for c in dem_cols], alpha=0.85)
ax.plot(r.index, r["supply"], color="black", lw=2, label="supply (production + Canada imports)")
ax.set_ylabel("Bcf/d")
ax.set_title("Weekly US gas balance: demand by component vs supply")
ax.legend(loc="upper left", fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(OUTPUTS / "07_balance_components.png", dpi=150)

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
axes[0].plot(r.index, r["actual_change"], label="EIA actual", lw=2)
axes[0].plot(r.index, r["implied_change"], label="Balance model", lw=1.5)
axes[0].axhline(0, color="grey", lw=0.5)
axes[0].set_ylabel("Bcf/week"); axes[0].legend(); axes[0].set_title("Balance model vs actual weekly storage change")
axes[1].bar(r.index, r["residual"], width=5, color="grey")
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylabel("Residual (Bcf)"); axes[1].set_title("What the balance can't explain")
fig.tight_layout()
fig.savefig(OUTPUTS / "08_balance_vs_actual.png", dpi=150)

worst = ok.reindex(ok["residual"].abs().sort_values(ascending=False).index).head(8)
print("\nLargest balance misses (check these for events: outages, storms, holidays):")
print(worst[["actual_change", "implied_change", "residual", "res_comm", "power_burn", "lng_exports"]].round(1).to_string())
print(f"\nCharts saved in {OUTPUTS}")
