"""Week 4b: the event study redone with the real market consensus.

Run:  python src/consensus_study.py   (after ensemble.py)
Needs data/consensus_investing.csv: release date, EIA actual change, consensus forecast
(Investing.com economic calendar, Nov 2020 - Dec 2026; the "Forecast" column is the
analyst-survey consensus).

Questions
  Q1. How accurate is the consensus, and how does our model compare?
  Q2. Do surprises vs consensus move front-month futures on report day?
  Q3. The trading question: when our model disagrees with consensus, does the actual number
      tend to land on our side? Regress (actual - consensus) on (ours - consensus).
      Slope > 0 with a solid t-stat = our model adds information the market hadn't priced.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUTS, PROCESSED, RAW, ROOT

w = pd.read_csv(PROCESSED / "weekly.csv", parse_dates=["week_ending"], index_col="week_ending")
fc = pd.read_csv(OUTPUTS / "forecasts_walkforward.csv", parse_dates=["week_ending"], index_col="week_ending")
cons = pd.read_csv(ROOT / "data" / "consensus_investing.csv", parse_dates=["release_date"])


def section(t):
    print("\n" + t + "\n" + "-" * len(t))


def week_for_release(d):
    """Storage week ending = the latest Friday at least 5 days before the release
    (Thursday release -> Friday 6 days earlier; holiday Wednesday release -> 5 days)."""
    x = d - pd.Timedelta(days=5)
    return x - pd.Timedelta(days=(x.weekday() - 4) % 7)


cons["week_ending"] = cons["release_date"].apply(week_for_release)
cons = cons.drop_duplicates("week_ending").set_index("week_ending").sort_index()
cons["eia_actual"] = w["storage_change"].reindex(cons.index)

section("Data checks")
mism = (cons["actual"] - cons["eia_actual"]).abs()
print(f"Weeks collected: {len(cons)}; matched to our EIA data: {cons['eia_actual'].notna().sum()}")
print(f"Investing.com 'actual' vs our EIA series: {int((mism <= 1).sum())} weeks agree within 1 Bcf, "
      f"{int((mism > 1).sum())} differ (EIA later revisions or reclassifications)")
bad = (cons["actual"] - cons["consensus"]).abs() > 100
print(f"Dropped as likely data-entry errors (|actual - consensus| > 100 Bcf): "
      f"{', '.join(str(d.date()) for d in cons.index[bad])}")
cons = cons[~bad & cons["consensus"].notna()]
# use the first-print actual from the release itself: that is what the market reacted to
cons["ours"] = fc["e3_adaptive"].reindex(cons.index)
d = cons.dropna(subset=["ours"])

section("Q1. Accuracy: consensus vs our model (same weeks)")
win = d.index.month.isin([11, 12, 1, 2, 3])
for name, col in [("Consensus", "consensus"), ("Our model (E3)", "ours")]:
    e = d["actual"] - d[col]
    print(f"{name:16} MAE {e.abs().mean():5.1f} Bcf | winter {e[win].abs().mean():5.1f} | "
          f"summer {e[~win].abs().mean():5.1f} | bias {e.mean():+.1f}")
gap = (d["ours"] - d["consensus"])
print(f"Our model vs consensus: they differ by {gap.abs().mean():.1f} Bcf on average "
      f"({len(d)} weeks, {d.index.min().date()} to {d.index.max().date()})")

section("Q2. Do surprises vs consensus move prices on report day?")
fut = pd.read_csv(RAW / "eia_nymex_c1.csv", parse_dates=["date"]).set_index("date")["nymex_c1"].dropna()
rows = []
for t, r in cons.iterrows():
    rel = r["release_date"]
    if rel not in fut.index:
        continue
    prev = fut[fut.index < rel]
    if prev.empty:
        continue
    rows.append({"week_ending": t, "ret_pct": np.log(fut[rel] / prev.iloc[-1]) * 100,
                 "surprise": r["actual"] - r["consensus"], "winter": t.month in (11, 12, 1, 2, 3)})
ev = pd.DataFrame(rows).set_index("week_ending")


def ols(x, y):
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    se = np.sqrt(res @ res / (len(y) - 2) * np.linalg.inv(X.T @ X).diagonal())
    return b, se, 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))


b, se, r2 = ols(ev["surprise"].values, ev["ret_pct"].values)
print(f"{len(ev)} report days ({ev.index.min().date()} to {ev.index.max().date()}; futures data ends Apr 2024)")
print(f"price change % = {b[0]:+.2f} {b[1]:+.3f} x surprise  (t-stat {b[1] / se[1]:.1f}, R^2 {r2:.2f})")
print(f"Reading: 10 Bcf more gas than the consensus expected -> front-month {10 * b[1]:+.1f}% on the day.")
for s, df in [("Winter", ev[ev["winter"]]), ("Summer", ev[~ev["winter"]])]:
    bs, ses, _ = ols(df["surprise"].values, df["ret_pct"].values)
    print(f"  {s}: {10 * bs[1]:+.1f}% per 10 Bcf (t-stat {bs[1] / ses[1]:.1f}, {len(df)} reports)")
big = ev[ev["surprise"].abs() >= 10]
print(f"Surprises of 10+ Bcf ({len(big)} days): price moved the expected way (opposite sign to the "
      f"surprise) on {(np.sign(big['ret_pct']) == -np.sign(big['surprise'])).mean():.0%} of them")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(ev["surprise"], ev["ret_pct"], s=16, alpha=0.7,
           c=np.where(ev["winter"], "tab:blue", "tab:orange"))
xs = np.linspace(ev["surprise"].min(), ev["surprise"].max(), 50)
ax.plot(xs, b[0] + b[1] * xs, color="black")
ax.axhline(0, lw=0.5, color="grey"); ax.axvline(0, lw=0.5, color="grey")
ax.set_xlabel("Surprise vs consensus (Bcf): actual - consensus  (+ = more gas)")
ax.set_ylabel("Front-month futures change on report day (%)")
ax.set_title(f"Storage surprises move prices: {10 * b[1]:+.1f}% per 10 Bcf (blue = winter)")
fig.tight_layout(); fig.savefig(OUTPUTS / "12_event_study.png", dpi=150)

section("Q3. When we disagree with consensus, who is right?")
y = (d["actual"] - d["consensus"]).values
x = (d["ours"] - d["consensus"]).values
b3, se3, r23 = ols(x, y)
print(f"(actual - consensus) = {b3[0]:+.2f} {b3[1]:+.3f} x (ours - consensus)   "
      f"(t-stat {b3[1] / se3[1]:.1f}, R^2 {r23:.2f}, {len(d)} weeks)")
print("Slope 0 = our disagreement is noise. Slope 1 = we are right every time we disagree.")
strong = np.abs(x) >= 10
hit = (np.sign(y[strong]) == np.sign(x[strong])).mean()
print(f"Weeks where we differ from consensus by 10+ Bcf: {strong.sum()}; actual landed on our side "
      f"of the consensus {hit:.0%} of the time (50% = coin flip)")
d.assign(gap=x, miss_vs_cons=y).to_csv(OUTPUTS / "consensus_comparison.csv")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(x, y, s=14, alpha=0.6)
xs = np.linspace(x.min(), x.max(), 50)
ax.plot(xs, b3[0] + b3[1] * xs, color="black")
ax.axhline(0, lw=0.5, color="grey"); ax.axvline(0, lw=0.5, color="grey")
ax.set_xlabel("Our forecast - consensus (Bcf)")
ax.set_ylabel("Actual - consensus (Bcf)")
ax.set_title("Does our model know something the consensus doesn't?")
fig.tight_layout(); fig.savefig(OUTPUTS / "15_model_vs_consensus.png", dpi=150)
print(f"\nCharts saved in {OUTPUTS}")
