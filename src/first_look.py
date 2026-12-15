"""Step 3: first look at the data + the benchmark every later model must beat.

Run:  python src/first_look.py
Saves charts to outputs/ and prints the benchmark error.

  1. Where is storage now vs its normal range? (EIA-style 5-year stats, same calendar date)
  2. How much does weather explain? (weekly storage change vs HDD)
  3. How good is the lazy forecast "this week = the 5-year average change for this date"?
"""
import matplotlib.pyplot as plt
import pandas as pd

from config import OUTPUTS, PROCESSED
from five_year import five_year_change, five_year_level

w = pd.read_csv(PROCESSED / "weekly.csv", parse_dates=["week_ending"], index_col="week_ending")

# 1. Storage vs 5-year range
lvl = five_year_level(w["storage_l48"])
recent = w.index >= w.index.max() - pd.Timedelta(days=3 * 365)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.fill_between(w.index[recent], lvl["min"][recent], lvl["max"][recent], alpha=0.2,
                label="Previous 5-year min-max")
ax.plot(w.index[recent], lvl["avg"][recent], ls="--", label="Previous 5-year average")
ax.plot(w.index[recent], w["storage_l48"][recent], lw=2, label="Actual")
ax.set_ylabel("Working gas in storage (Bcf)")
ax.set_title("US Lower 48 gas storage vs 5-year range")
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUTS / "01_storage_vs_5yr.png", dpi=150)

latest = w.index.max()
gap = w.loc[latest, "storage_l48"] - lvl.loc[latest, "avg"]
print(f"Latest week ({latest.date()}): storage {w.loc[latest, 'storage_l48']:.0f} Bcf, "
      f"change {w.loc[latest, 'storage_change']:+.0f} Bcf, 5-yr avg {lvl.loc[latest, 'avg']:.0f} Bcf, "
      f"{gap:+.0f} Bcf ({gap / lvl.loc[latest, 'avg']:+.1%})")

# 2. Weather vs storage change
d = w[["hdd", "cdd", "storage_change"]].dropna()
fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(d["hdd"], d["storage_change"], c=d.index.month, cmap="twilight", s=12)
ax.set_xlabel("Heating degree days in the week")
ax.set_ylabel("Weekly storage change (Bcf)")
ax.set_title("Colder weeks pull more gas out of storage")
fig.colorbar(sc, label="Month")
fig.tight_layout()
fig.savefig(OUTPUTS / "02_change_vs_hdd.png", dpi=150)
print(f"Correlation between weekly HDD and storage change: {d['hdd'].corr(d['storage_change']):.2f}")

# 3. Benchmark
bench = pd.DataFrame({"actual": w["storage_change"],
                      "forecast": five_year_change(w["storage_l48"])}).dropna()
bench["miss"] = bench["actual"] - bench["forecast"]
winter = bench.index.month.isin([11, 12, 1, 2, 3])
print(f"\nBenchmark (5-year average change, same calendar date) over {len(bench)} weeks:")
print(f"  MAE all weeks : {bench['miss'].abs().mean():.1f} Bcf")
print(f"  MAE winter    : {bench['miss'][winter].abs().mean():.1f} Bcf  (Nov-Mar)")
print(f"  MAE summer    : {bench['miss'][~winter].abs().mean():.1f} Bcf  (Apr-Oct)")
top = bench.reindex(bench["miss"].abs().sort_values(ascending=False).index).head(10)
print("  10 biggest misses:")
print(top.round(0).to_string())
bench.to_csv(OUTPUTS / "benchmark_5yr_avg.csv")
print(f"\nCharts saved in {OUTPUTS}")
