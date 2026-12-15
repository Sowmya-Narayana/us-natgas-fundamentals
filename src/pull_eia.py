"""Step 1a: download EIA data (storage, prices, monthly supply/demand, hourly-grid power burn).

Run:  python src/pull_eia.py
Saves one CSV per series in data/raw/.
"""
import time

import pandas as pd
import requests

from config import EIA_API_KEY, EIA_SERIES, RAW, START_DATE

BASE = "https://api.eia.gov/v2"


def get(url, params, tries=3):
    """GET with a few retries; EIA's API is sometimes slow."""
    for i in range(tries):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        print(f"  HTTP {r.status_code}, retrying...")
        time.sleep(2 * (i + 1))
    r.raise_for_status()


def pull_series(name, series_id):
    data = get(f"{BASE}/seriesid/{series_id}", {"api_key": EIA_API_KEY})
    rows = data.get("response", {}).get("data", [])
    if not rows:
        print(f"  WARNING: no rows for {name} ({series_id}). Check the ID on the EIA browser.")
        return
    df = pd.DataFrame(rows)[["period", "value"]]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.rename(columns={"period": "date", "value": name}).sort_values("date")
    df = df[df["date"] >= START_DATE[: len(df["date"].iloc[0])]]
    df.to_csv(RAW / f"eia_{name}.csv", index=False)
    print(f"  {name}: {len(df)} rows, {df['date'].iloc[0]} to {df['date'].iloc[-1]}")


def pull_gas_generation():
    """Daily gas-fired generation for the Lower 48 (MWh), from EIA-930.

    This is the 'alternative data' piece: grid data turned into a gas demand estimate.
    Fuel-type data starts mid-2018. The API returns max 5,000 rows per call, so we page.
    """
    url = f"{BASE}/electricity/rto/daily-fuel-type-data/data/"
    params = {
        "api_key": EIA_API_KEY,
        "frequency": "daily",
        "data[0]": "value",
        "facets[respondent][]": "US48",
        "facets[fueltype][]": "NG",
        "facets[timezone][]": "Eastern",
        "start": "2018-07-01",
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
    }
    rows, offset = [], 0
    while True:
        params["offset"] = offset
        chunk = get(url, params).get("response", {}).get("data", [])
        rows += chunk
        if len(chunk) < 5000:
            break
        offset += 5000
    if not rows:
        print("  WARNING: no EIA-930 rows. Check facets on the EIA browser (electricity > rto).")
        return
    df = pd.DataFrame(rows)[["period", "value"]]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.rename(columns={"period": "date", "value": "gas_gen_mwh"}).sort_values("date")
    df.to_csv(RAW / "eia_gas_generation_daily.csv", index=False)
    print(f"  gas_generation: {len(df)} days, {df['date'].iloc[0]} to {df['date'].iloc[-1]}")


if __name__ == "__main__":
    if not EIA_API_KEY:
        raise SystemExit('Set your key first:  export EIA_API_KEY="your_key"')
    print("Pulling EIA series...")
    for name, sid in EIA_SERIES.items():
        try:
            pull_series(name, sid)
        except Exception as e:  # keep going so one bad ID doesn't stop everything
            print(f"  FAILED {name}: {e}")
    print("Pulling EIA-930 gas-fired generation...")
    pull_gas_generation()
    print("Done.")
