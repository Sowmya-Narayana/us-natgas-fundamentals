"""Week 4: from storage to price (Part C of the plan).

Run:  python src/price_study.py   (after ensemble.py)
Charts 12-14 in outputs/.

C1. Event study: do storage surprises move gas prices on report day?
    surprise = actual change - expected change
    "Expected" = our best walk-forward forecast (E3). Real desks use analyst surveys
    (Reuters/Bloomberg), which sit behind paywalls. Using a model instead adds noise to the
    surprise, which biases the measured price effect towards zero, so treat our slope as a
    lower bound.
    Price: NYMEX front-month futures (contract 1) from EIA, close on report day vs the day
    before. EIA stopped publishing this series in April 2024, so the sample is 2021 to
    early 2024. Henry Hub SPOT is not used for this: spot gas trades early in the morning,
    before the 10:30 a.m. Eastern release.

C2. Season-end outlook: where does storage end March 2027, and what might that mean for price?
    Run the weather regression forward from the latest week under normal, cold (+10% HDD)
    and warm (-10% HDD) weather, then turn the end-March surplus/deficit vs the 5-year
    average into a rough price range with a simple "fair value" regression.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUTS, PROCESSED, RAW
from five_year import five_year_level


def section(t):
    print("\n" + t + "\n" + "-" * len(t))


w = pd.read_csv(PROCESSED / "weekly.csv", parse_dates=["week_ending"], index_col="week_ending")
fc = pd.read_csv(OUTPUTS / "forecasts_walkforward.csv", parse_dates=["week_ending"], index_col="week_ending")


def daily_price(name):
    df = pd.read_csv(RAW / f"eia_{name}.csv", parse_dates=["date"]).set_index("date")[name]
    return df.dropna().sort_index()


# ------------------------------------------------------------------ C1 event study
section("C1. Do storage surprises move prices on report day?")
fut = daily_price("nymex_c1")
rows = []
for t in fc.index:
    if w.loc[t, "holiday_week"] or (t + pd.Timedelta(days=6)) > fut.index.max():
        continue                                   # holiday weeks: release day shifts
    rel = t + pd.Timedelta(days=6)                 # Thursday after the Friday week-end
    if rel not in fut.index:
        continue
    prev = fut[fut.index < rel]
    if prev.empty:
        continue
    ret = np.log(fut[rel] / prev.iloc[-1]) * 100
    rows.append({"week_ending": t, "release": rel, "ret_pct": ret,
                 "surprise": fc.loc[t, "actual"] - fc.loc[t, "e3_adaptive"],
                 "surprise_vs_5yr": fc.loc[t, "actual"] - fc.loc[t, "m1_benchmark"],
                 "winter": t.month in (11, 12, 1, 2, 3)})
ev = pd.DataFrame(rows).dropna()
print(f"Report days in sample: {len(ev)} ({ev['release'].min().date()} to {ev['release'].max().date()})")


def ols(x, y):
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ b
    se = np.sqrt(resid @ resid / (len(y) - 2) * np.linalg.inv(X.T @ X).diagonal())
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, r2


for label, col in [("our model (E3)", "surprise"), ("5-yr average", "surprise_vs_5yr")]:
    b, se, r2 = ols(ev[col].values, ev["ret_pct"].values)
    print(f"Surprise vs {label:14}: price change % = {b[0]:+.2f} {b[1]:+.3f} x surprise   "
          f"(t-stat {b[1] / se[1]:.1f}, R^2 {r2:.2f})")
b, se, r2 = ols(ev["surprise"].values, ev["ret_pct"].values)
print(f"Reading: a storage change 10 Bcf bigger than expected (more gas) moves the front-month "
      f"price {10 * b[1]:+.1f}% on the day.")
print("A t-stat beyond about +/-2 means the effect is unlikely to be chance. The 5-year-average "
      "'surprise' should work worse: the market already expects more than a seasonal average.")
for season, df in [("Winter", ev[ev["winter"]]), ("Summer", ev[~ev["winter"]])]:
    bs, ses, r2s = ols(df["surprise"].values, df["ret_pct"].values)
    print(f"  {season}: {10 * bs[1]:+.1f}% per 10 Bcf (t-stat {bs[1] / ses[1]:.1f}, {len(df)} reports)")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(ev["surprise"], ev["ret_pct"], s=14, alpha=0.7, c=np.where(ev["winter"], "tab:blue", "tab:orange"))
xs = np.linspace(ev["surprise"].min(), ev["surprise"].max(), 50)
ax.plot(xs, b[0] + b[1] * xs, color="black")
ax.axhline(0, lw=0.5, color="grey"); ax.axvline(0, lw=0.5, color="grey")
ax.set_xlabel("Storage surprise (Bcf): actual - our forecast  (+ = more gas than expected)")
ax.set_ylabel("Front-month futures change on report day (%)")
ax.set_title("More gas than expected -> lower prices (blue = winter, orange = summer)")
fig.tight_layout(); fig.savefig(OUTPUTS / "12_event_study.png", dpi=150)

# ------------------------------------------------------------------ C2 scenarios
section("C2. Where does storage end March 2027?")
last = w.index.max()
end = pd.Timestamp("2027-03-26")                                  # last Friday of March 2027
future = pd.date_range(last + pd.Timedelta(days=7), end, freq="W-FRI")

# weather regression fitted on all history (same features as model 2)
def feats(idx, hdd, cdd, hol):
    doy = 2 * np.pi * idx.dayofyear / 365.25
    return np.column_stack([np.ones(len(idx)), hdd, hdd ** 2, cdd, cdd ** 2,
                            np.sin(doy), np.cos(doy), hol])


ok = w[["storage_change", "hdd", "cdd", "holiday_week"]].dropna()
beta, *_ = np.linalg.lstsq(feats(ok.index, ok["hdd"], ok["cdd"], ok["holiday_week"]),
                           ok["storage_change"], rcond=None)
recent_bias = (fc["actual"] - fc["m2_weather"]).iloc[-52:].mean()
print(f"Weather regression's average miss over the last 52 weeks: {recent_bias:+.1f} Bcf/week "
      f"(added back as a correction: it captures structural change like LNG growth)")

# normal weather for each future week: average of the same calendar week, previous 10 years
dd = pd.read_csv(RAW / "noaa_degree_days_daily.csv", parse_dates=["date"]).set_index("date")
def normal_week(t, col):
    vals = []
    for k in range(1, 11):
        e = t - pd.DateOffset(years=k)
        vals.append(dd[col].loc[e - pd.Timedelta(days=6): e].sum())
    return np.mean(vals)


norm = pd.DataFrame({"hdd": [normal_week(t, "hdd") for t in future],
                     "cdd": [normal_week(t, "cdd") for t in future]}, index=future)
hol = [int(any((d.month, d.day) in [(12, 25), (1, 1)] for d in pd.date_range(t - pd.Timedelta(days=6), t)))
       for t in future]
start = w.loc[last, "storage_l48"]
paths, endings = {}, {}
for name, k in [("Normal weather", 1.0), ("Cold (+10% HDD)", 1.1), ("Warm (-10% HDD)", 0.9)]:
    chg = feats(future, norm["hdd"] * k, norm["cdd"], hol) @ beta + recent_bias
    paths[name] = start + np.cumsum(chg)
    endings[name] = paths[name][-1]

# 5-year average for the end date, EIA-style (same calendar date, previous 5 years)
lvl = w["storage_l48"].resample("D").interpolate("time")
five = np.mean([lvl.get(end - pd.DateOffset(years=k), np.nan) for k in range(1, 6)])
print(f"Start: {start:.0f} Bcf on {last.date()}. 5-year average for {end.date()}: {five:.0f} Bcf")
scen = pd.DataFrame({"end_March_storage": endings})
scen["vs_5yr_bcf"] = scen["end_March_storage"] - five
scen["vs_5yr_pct"] = scen["vs_5yr_bcf"] / five * 100
print("Cross-check: EIA's November 2026 Short-Term Energy Outlook expects end-March inventories "
      "about 4% above the five-year average.")

# fair value: weekly Henry Hub spot vs storage surplus %, history from 2015
spot = daily_price("henry_hub_spot").resample("W-FRI").mean()
five_hist = five_year_level(w["storage_l48"])["avg"]
fv = pd.DataFrame({"price": spot, "surplus_pct": (w["storage_l48"] / five_hist - 1) * 100}).dropna()
fv = fv[fv["price"] > 0]
bf, sef, r2f = ols(fv["surplus_pct"].values, np.log(fv["price"].values))
resid_sd = np.std(np.log(fv["price"].values) - (bf[0] + bf[1] * fv["surplus_pct"].values))
print(f"\nFair-value regression (weekly, {fv.index.min().year}-{fv.index.max().year}): "
      f"log(price) = {bf[0]:.2f} {bf[1]:+.3f} x surplus%   (t-stat {bf[1] / sef[1]:.1f}, R^2 {r2f:.2f})")
print(f"Reading: each 1% more gas in storage than normal goes with a price about "
      f"{(np.exp(bf[1]) - 1) * 100:+.1f}% different.")
print(f"R^2 of {r2f:.2f} means storage explains only part of price; LNG demand abroad, production "
      f"and market regime matter too. So the ranges below are wide on purpose.")
scen["fair_value_$"] = np.exp(bf[0] + bf[1] * scen["vs_5yr_pct"])
scen["range_low_$"] = scen["fair_value_$"] * np.exp(-resid_sd)
scen["range_high_$"] = scen["fair_value_$"] * np.exp(resid_sd)
print("\nScenario table (price = Henry Hub $/MMBtu implied by the end-March surplus; range = +/-1 "
      "standard deviation of the regression's error):")
print(scen.round(1).to_string())
print(f"Latest Henry Hub spot weekly average: ${spot.dropna().iloc[-1]:.2f}/MMBtu")

fig, ax = plt.subplots(figsize=(9, 4.5))
hist = w["storage_l48"][w.index >= last - pd.Timedelta(days=120)]
ax.plot(hist.index, hist, color="black", lw=2, label="Actual")
for n, p in paths.items():
    ax.plot(future, p, lw=1.5, ls="--", label=n)
ax.axhline(five, color="grey", lw=1, ls=":", label=f"5-yr avg for end-March ({five:.0f})")
ax.set_ylabel("Working gas in storage (Bcf)")
ax.set_title("Storage path to end-March 2027 under three weather cases")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUTPUTS / "13_scenarios.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(fv["surplus_pct"], fv["price"], c=fv.index.year, s=8, cmap="viridis")
xs = np.linspace(fv["surplus_pct"].min(), fv["surplus_pct"].max(), 50)
ax.plot(xs, np.exp(bf[0] + bf[1] * xs), color="black")
ax.set_xlabel("Storage vs 5-year average (%)"); ax.set_ylabel("Henry Hub spot ($/MMBtu)")
ax.set_title("More gas in storage, lower price (colour = year)")
fig.colorbar(sc, label="Year"); fig.tight_layout(); fig.savefig(OUTPUTS / "14_fair_value.png", dpi=150)
print(f"\nCharts saved in {OUTPUTS}")
