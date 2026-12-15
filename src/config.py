"""Settings shared by all scripts. Edit START_DATE or HEAT_RATE here, nowhere else."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
for p in (RAW, PROCESSED, OUTPUTS):
    p.mkdir(parents=True, exist_ok=True)

# Free key from https://www.eia.gov/opendata/register.php
# Set it in the terminal before running:  export EIA_API_KEY="your_key"
EIA_API_KEY = os.environ.get("EIA_API_KEY", "")

START_DATE = "2015-01-01"

# Weather is pulled from earlier so every week from 2015 has a 10-year "normal" to compare to
NOAA_START_YEAR = 2005

# EIA series IDs (the older "v1" style IDs, read through the API v2 /seriesid/ route).
# If one fails, search the ID on https://www.eia.gov/opendata/browser/ and fix it here.
EIA_SERIES = {
    # weekly working gas in storage, Bcf, week ending Friday
    "storage_l48": "NG.NW2_EPG0_SWO_R48_BCF.W",
    "storage_east": "NG.NW2_EPG0_SWO_R31_BCF.W",
    "storage_midwest": "NG.NW2_EPG0_SWO_R32_BCF.W",
    "storage_south_central": "NG.NW2_EPG0_SWO_R33_BCF.W",
    "storage_mountain": "NG.NW2_EPG0_SWO_R34_BCF.W",
    "storage_pacific": "NG.NW2_EPG0_SWO_R35_BCF.W",
    # daily prices, $/MMBtu
    "henry_hub_spot": "NG.RNGWHHD.D",
    "nymex_c1": "NG.RNGC1.D",
    "nymex_c2": "NG.RNGC2.D",
    "nymex_c3": "NG.RNGC3.D",
    "nymex_c4": "NG.RNGC4.D",
    # monthly volumes, MMcf per month
    "dry_production": "NG.N9070US2.M",
    "imports_canada_pipeline": "NG.N9102CN2.M",
    "exports_lng": "NG.N9133US2.M",
    "exports_mexico_pipeline": "NG.N9132MX2.M",
    "cons_residential": "NG.N3010US2.M",
    "cons_commercial": "NG.N3020US2.M",
    "cons_industrial": "NG.N3035US2.M",
    "cons_power": "NG.N3045US2.M",
}

# Power burn conversion (Part A, step 3).
# Average heat rate of the gas fleet in MMBtu per MWh. A starting guess; calibrate it
# in Week 2 so monthly power burn matches EIA's cons_power series.
HEAT_RATE_MMBTU_PER_MWH = 7.5
MMBTU_PER_MCF = 1.037  # ~1,037 Btu per cubic foot

# NOAA CPC population-weighted degree days (daily, by year)
NOAA_DD_URL = (
    "https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/"
    "{year}/Population.{kind}.txt"
)
