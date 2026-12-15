"""5-year statistics the way EIA computes them: same CALENDAR DATE in each of the previous 5 years.

Why not match by week number? Week 49 of 2021 ended 10 Dec, but week 49 of 2026 ended
4 Dec. In early winter storage falls ~100 Bcf a week, so a 6-day mismatch shifts the
average by tens of Bcf. Our first version did that and overstated the surplus by 47 Bcf.

Method: turn the weekly level into a daily series by straight-line interpolation between
report dates, then read off the value on the same month-day in each prior year.
"""
import numpy as np
import pandas as pd


def _daily(level):
    return level.dropna().resample("D").interpolate("time")


def _same_date(t, k):
    """Date k years before t (28 Feb if t is 29 Feb)."""
    try:
        return t.replace(year=t.year - k)
    except ValueError:
        return t.replace(year=t.year - k, day=28)


def five_year_level(level, years=5):
    """DataFrame (avg, min, max) of storage on the same calendar date in the prior `years` years."""
    d = _daily(level)
    out = {}
    for t in level.index:
        vals = [d.get(_same_date(t, k), np.nan) for k in range(1, years + 1)]
        out[t] = (np.mean(vals), np.min(vals), np.max(vals)) if not np.isnan(vals).any() else (np.nan,) * 3
    return pd.DataFrame.from_dict(out, orient="index", columns=["avg", "min", "max"])


def five_year_change(level, years=5):
    """Average 7-day change on the same calendar dates in the prior `years` years.

    This is the benchmark forecast: 'this week will look like an average week at this time of year'.
    """
    d = _daily(level)
    out = {}
    for t in level.index:
        vals = []
        for k in range(1, years + 1):
            a = _same_date(t, k)
            vals.append(d.get(a, np.nan) - d.get(a - pd.Timedelta(days=7), np.nan))
        out[t] = np.mean(vals) if not np.isnan(vals).any() else np.nan
    return pd.Series(out, name="five_year_avg_change")
