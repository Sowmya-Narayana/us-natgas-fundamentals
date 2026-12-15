"""Step 2: combine everything into ONE weekly table, aligned to the EIA storage week.

Run:  python src/build_weekly.py
Saves data/processed/weekly.csv

Key alignment rule: EIA's storage week ENDS ON FRIDAY (the report comes out the next
Thursday). So every daily series is summed or averaged over Saturday-to-Friday weeks
("W-FRI" in pandas). Getting this wrong quietly ruins every later result.

Units in the output:
  storage_*            Bcf (level at week end)
  storage_change       Bcf (this week's level minus last week's; + = injection)
  hdd, cdd             degree days summed over the week
  henry_hub, nymex_c1  $/MMBtu, average over the week
  *_bcfd               Bcf per day (monthly volumes spread evenly over the days)
  power_burn_bcfd      Bcf per day, estimated from grid data
"""
import pandas as pd

from config import HEAT_RATE_MMBTU_PER_MWH, MMBTU_PER_MCF, PROCESSED, RAW

WEEK = "W-FRI"


def load(name):
    path = RAW / f"{name}.csv"
    if not path.exists():
        print(f"  missing {path.name} (skipped)")
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def weekly_storage():
    cols = []
    for region in ["l48", "east", "midwest", "mountain", "pacific", "south_central"]:
        df = load(f"eia_storage_{region}")
        if df is not None:
            cols.append(df.resample(WEEK).last())
    w = pd.concat(cols, axis=1)
    w["storage_change"] = w["storage_l48"].diff()
    return w


def weekly_prices():
    cols = []
    for name in ["henry_hub_spot", "nymex_c1", "nymex_c2"]:
        df = load(f"eia_{name}")
        if df is not None:
            cols.append(df.resample(WEEK).mean())
    return pd.concat(cols, axis=1) if cols else None


def weekly_weather():
    """Weekly HDD/CDD, their 10-year normals, and the anomaly (actual - normal).

    Normal for a day = average of the same calendar day over the previous 10 years.
    Example: if 15 Jan averaged 30 HDD over 2016-2025 and 15 Jan 2026 had 38 HDD,
    the anomaly that day is +8 (colder than normal). Weekly values are 7-day sums.
    Traders react to anomalies, not raw weather: a cold January is expected; a colder-
    than-normal January is news.
    """
    df = load("noaa_degree_days_daily")
    if df is None:
        return None
    df = df[~((df.index.month == 2) & (df.index.day == 29))]  # drop leap days for clean matching
    md = df.index.strftime("%m-%d")
    for col in ["hdd", "cdd"]:
        wide = df[col].groupby([df.index.year, md]).first().unstack()  # rows = year, cols = month-day
        normal = wide.shift(1).rolling(10, min_periods=10).mean()      # previous 10 years only
        df[f"{col}_normal"] = [normal.at[y, m] if y in normal.index else float("nan")
                               for y, m in zip(df.index.year, md)]
        df[f"{col}_anom"] = df[col] - df[f"{col}_normal"]
    return df.resample(WEEK).sum(min_count=6)


def holiday_flags(index):
    """1 if the storage week contains a US holiday that changes demand/reporting."""
    flags = []
    for end in index:
        days = pd.date_range(end - pd.Timedelta(days=6), end)
        thanksgiving = [d for d in days if d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28]
        fixed = [d for d in days if (d.month, d.day) in [(12, 25), (1, 1), (7, 4)]]
        flags.append(int(bool(thanksgiving or fixed)))
    return flags


def monthly_to_weekly_bcfd():
    """Monthly MMcf -> Bcf/d, then give every day of the month that rate, then average by week.

    Example: 3,100,000 MMcf of production in a 31-day month
             = 3,100 Bcf / 31 days = 100 Bcf/d for each day of that month.
    """
    names = ["dry_production", "imports_canada_pipeline", "exports_lng",
             "exports_mexico_pipeline", "cons_residential", "cons_commercial",
             "cons_industrial", "cons_power"]
    out = []
    for n in names:
        df = load(f"eia_{n}")
        if df is None:
            continue
        m = df[n] / 1000  # MMcf -> Bcf
        m.index = m.index.to_period("M")
        bcfd = m / m.index.days_in_month
        daily = bcfd.reindex(pd.period_range(bcfd.index.min(), bcfd.index.max(), freq="M"))
        days = pd.date_range(daily.index.min().start_time, daily.index.max().end_time.normalize(), freq="D")
        s = pd.Series(daily.loc[days.to_period("M")].values, index=days, name=f"{n}_bcfd")
        out.append(s.resample(WEEK).mean())
    return pd.concat(out, axis=1) if out else None


def weekly_power_burn():
    """Grid generation (MWh/day) -> gas burned (Bcf/d).

    gas (MMBtu) = MWh x heat rate (MMBtu/MWh)
    gas (Bcf)   = MMBtu / 1.037 (MMBtu per Mcf) / 1,000,000 (Mcf per Bcf)
    Example: 5,000,000 MWh x 7.5 = 37.5m MMBtu -> /1.037 -> ~36.2m Mcf -> ~36 Bcf/d
    """
    df = load("eia_gas_generation_daily")
    if df is None:
        return None
    bcfd = df["gas_gen_mwh"] * HEAT_RATE_MMBTU_PER_MWH / MMBTU_PER_MCF / 1e6
    return bcfd.resample(WEEK).mean().rename("power_burn_bcfd").to_frame()


if __name__ == "__main__":
    parts = [weekly_storage(), weekly_prices(), weekly_weather(),
             monthly_to_weekly_bcfd(), weekly_power_burn()]
    weekly = pd.concat([p for p in parts if p is not None], axis=1, sort=True)
    weekly = weekly[weekly["storage_l48"].notna()]
    weekly.index.name = "week_ending"
    weekly["week_of_year"] = weekly.index.isocalendar().week.astype(int)
    weekly["holiday_week"] = holiday_flags(weekly.index)
    weekly.to_csv(PROCESSED / "weekly.csv")
    print(f"Saved {len(weekly)} weeks x {weekly.shape[1]} columns "
          f"({weekly.index.min().date()} to {weekly.index.max().date()})")
    print("Missing values per column (expect some at the start/end of monthly and grid data):")
    print(weekly.isna().sum().to_string())
