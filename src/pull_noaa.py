"""Step 1b: download NOAA population-weighted heating and cooling degree days (daily, US total).

Run:  python src/pull_noaa.py
Saves data/raw/noaa_degree_days_daily.csv with columns date, hdd, cdd.

The NOAA files are pipe-separated text: a few header lines, then a row of dates
("Region|20250101|20250102|...") and one row per region. We keep the CONUS row
(the 48 contiguous states).
"""
import io
from datetime import date

import pandas as pd
import requests

from config import NOAA_DD_URL, NOAA_START_YEAR, RAW


def parse_cpc(text):
    lines = [l.strip() for l in text.splitlines() if "|" in l]
    header = next(l for l in lines if l.lower().startswith("region"))
    conus = next(l for l in lines if l.upper().startswith("CONUS"))
    dates = header.split("|")[1:]
    vals = conus.split("|")[1:]
    s = pd.Series(pd.to_numeric(vals, errors="coerce"),
                  index=pd.to_datetime(dates, format="%Y%m%d", errors="coerce"))
    return s[s.index.notna()]


def pull(kind):
    out = []
    for year in range(NOAA_START_YEAR, date.today().year + 1):
        url = NOAA_DD_URL.format(year=year, kind=kind)
        r = requests.get(url, timeout=60)
        if r.status_code != 200:
            print(f"  {kind} {year}: HTTP {r.status_code} (skipped)")
            continue
        try:
            out.append(parse_cpc(r.text))
            print(f"  {kind} {year}: ok")
        except StopIteration:
            print(f"  {kind} {year}: couldn't find the Region/CONUS rows. Open the file in a "
                  f"browser and adjust parse_cpc(). URL: {url}")
    return pd.concat(out) if out else pd.Series(dtype=float)


if __name__ == "__main__":
    hdd = pull("Heating")
    cdd = pull("Cooling")
    df = pd.DataFrame({"hdd": hdd, "cdd": cdd})
    df.index.name = "date"
    df.sort_index().to_csv(RAW / "noaa_degree_days_daily.csv")
    print(f"Saved {len(df)} days.")
