"""Step 4: prove the data is right, then look one level deeper.

Run:  python src/checks.py
Prints a report and saves charts to outputs/.

  A. Reconcile with EIA's published report for the latest week
  B. Data-quality checks (gaps, regions vs total, suspicious weeks)
  C. Regional view: which regions are long or short vs their own 5-year average
  D. Weather anomaly: how much of the benchmark's miss is just "colder/warmer than normal"
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUTS, PROCESSED
from five_year import five_year_change, five_year_level

w = pd.read_csv(PROCESSED / "weekly.csv", parse_dates=["week_ending"], index_col="week_ending")
REGIONS = ["east", "midwest", "mountain", "pacific", "south_central"]

# Figures typed in from EIA's Weekly Natural Gas Storage Report (ir.eia.gov/ngs/ngs.html).
# Update these each week from the new release.
EIA_PUBLISHED = {
    "week_ending": "2026-12-04",
    "storage": 3811,
    "net_change": -23,
    "five_year_avg": 3642,
    "year_ago": 3771,  # 3,811 - 40: stocks were 40 Bcf above last year (EIA: 3,746 on 5 Dec 2025)
}


def line(title):
    print("\n" + title + "\n" + "-" * len(title))


# ---------------------------------------------------------------- A. reconcile
line("A. Reconciliation with EIA's published report")
t = pd.Timestamp(EIA_PUBLISHED["week_ending"])
lvl = five_year_level(w["storage_l48"])
daily = w["storage_l48"].resample("D").interpolate("time")
ours = {
    "storage": w.loc[t, "storage_l48"],
    "net_change": w.loc[t, "storage_change"],
    "five_year_avg": lvl.loc[t, "avg"],
    "year_ago": daily.get(t - pd.DateOffset(years=1), np.nan),
}
rec = pd.DataFrame({"ours": ours, "EIA": {k: EIA_PUBLISHED[k] for k in ours}})
rec["difference"] = rec["ours"] - rec["EIA"]
print(rec.round(0).to_string())
print("Differences of a few Bcf are expected (EIA rounds and its 5-year average uses its own "
      "interpolation). Anything over ~10 Bcf means a method problem.")

# ---------------------------------------------------------------- B. data quality
line("B. Data-quality checks")
gaps = w.index.to_series().diff().dt.days.value_counts()
print(f"Spacing between weeks (days: count): {gaps.to_dict()}  -> all 7 means no missing weeks")
region_sum = w[[f"storage_{r}" for r in REGIONS]].sum(axis=1)
diff = (region_sum - w["storage_l48"]).abs()
print(f"Regions vs Lower 48 total: max gap {diff.max():.1f} Bcf, average {diff.mean():.2f} Bcf "
      f"(rounding only if under ~3 Bcf)")

# Suspicious weeks: change far from what weather alone predicts. These are the weeks to
# check against EIA's notes for reclassifications or revisions (gas moved between
# categories on paper, not physically), which would distort any model.
fit = w[["storage_change", "hdd", "cdd"]].dropna()
X = np.column_stack([np.ones(len(fit)), fit["hdd"], fit["cdd"]])
beta, *_ = np.linalg.lstsq(X, fit["storage_change"], rcond=None)
resid = fit["storage_change"] - X @ beta
z = (resid - resid.mean()) / resid.std()
sus = fit.assign(weather_predicted=X @ beta, z_score=z)[z.abs() > 3]
print(f"Weeks more than 3 standard deviations away from a weather-only fit: {len(sus)}")
if len(sus):
    print(sus[["storage_change", "weather_predicted", "hdd", "z_score"]].round(1).to_string())
    print("-> For each, check the EIA report notes: real event (storm) or reclassification?")
print(f"Holiday weeks flagged: {int(w['holiday_week'].sum())}")

# ---------------------------------------------------------------- C. regions
line("C. Regional view (latest week vs each region's own 5-year average)")
rows = {}
fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), sharex=True)
recent = w.index >= w.index.max() - pd.Timedelta(days=2 * 365)
for ax, r in zip(axes, REGIONS):
    s = w[f"storage_{r}"]
    st = five_year_level(s)
    rows[r] = {"storage": s.iloc[-1], "5yr_avg": st["avg"].iloc[-1],
               "vs_5yr_bcf": s.iloc[-1] - st["avg"].iloc[-1],
               "vs_5yr_pct": (s.iloc[-1] / st["avg"].iloc[-1] - 1) * 100,
               "week_change": s.diff().iloc[-1]}
    ax.fill_between(s.index[recent], st["min"][recent], st["max"][recent], alpha=0.2)
    ax.plot(s.index[recent], st["avg"][recent], ls="--", lw=1)
    ax.plot(s.index[recent], s[recent], lw=1.8)
    ax.set_title(r.replace("_", " ").title())
    ax.tick_params(axis="x", labelrotation=45, labelsize=7)
axes[0].set_ylabel("Bcf")
fig.suptitle("Storage by region vs previous 5-year range (band) and average (dashed)")
fig.tight_layout()
fig.savefig(OUTPUTS / "03_regions_vs_5yr.png", dpi=150)
reg = pd.DataFrame(rows).T
print(reg.round(1).to_string())
print("South Central's salt caverns can inject even in winter; East/Midwest move with heating demand.")

# ---------------------------------------------------------------- D. weather anomaly
line("D. How much of the benchmark miss is weather anomaly?")
bench = pd.DataFrame({"actual": w["storage_change"],
                      "forecast": five_year_change(w["storage_l48"]),
                      "hdd_anom": w["hdd_anom"], "cdd_anom": w["cdd_anom"]}).dropna()
bench["miss"] = bench["actual"] - bench["forecast"]
winter = bench[bench.index.month.isin([11, 12, 1, 2, 3])]
summer = bench[bench.index.month.isin([6, 7, 8, 9])]
for name, df, col in [("Winter (Nov-Mar)", winter, "hdd_anom"), ("Summer (Jun-Sep)", summer, "cdd_anom")]:
    slope, intercept = np.polyfit(df[col], df["miss"], 1)
    r2 = df[col].corr(df["miss"]) ** 2
    print(f"{name}: miss = {intercept:.1f} + {slope:.2f} x {col}  |  R^2 = {r2:.2f}  ({len(df)} weeks)")
    print(f"  Reading: each 10 degree days {'colder' if col == 'hdd_anom' else 'hotter'} than normal "
          f"in a week -> storage change {10 * slope:+.0f} Bcf vs the 5-year average week.")
    print(f"  R^2 of {r2:.2f} means weather anomaly alone explains {r2:.0%} of the benchmark's miss.")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(winter["hdd_anom"], winter["miss"], s=14, alpha=0.7)
xs = np.linspace(winter["hdd_anom"].min(), winter["hdd_anom"].max(), 50)
s, i = np.polyfit(winter["hdd_anom"], winter["miss"], 1)
ax.plot(xs, i + s * xs, color="black", lw=1)
ax.axhline(0, lw=0.5, color="grey"); ax.axvline(0, lw=0.5, color="grey")
ax.set_xlabel("Weekly HDD anomaly (+ = colder than 10-year normal)")
ax.set_ylabel("Benchmark miss: actual - 5-yr avg change (Bcf)")
ax.set_title("Winter: the benchmark misses mostly because weather isn't normal")
fig.tight_layout()
fig.savefig(OUTPUTS / "04_miss_vs_hdd_anomaly.png", dpi=150)
print(f"\nCharts saved in {OUTPUTS}")
