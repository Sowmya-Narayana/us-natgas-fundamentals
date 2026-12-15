"""Dashboard: run the pipeline first, then  streamlit run app.py
Free hosting: push the repo to GitHub and deploy on share.streamlit.io (include outputs/ CSVs).
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).parent / "outputs"
st.set_page_config(page_title="US natural gas storage", layout="wide")
st.title("US natural gas storage: weekly forecast and fundamentals")

v2 = pd.read_csv(OUT / "forecasts_v2.csv", parse_dates=[0], index_col=0)
live = pd.read_csv(OUT / "live_forecasts.csv") if (OUT / "live_forecasts.csv").exists() else None

if live is not None and len(live):
    r = live.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forecast, week ending {r['week_ending']}", f"{r['forecast']:+.0f} Bcf")
    c2.metric("80% range", f"{r['low_80']:+.0f} to {r['high_80']:+.0f} Bcf")
    c3.metric("EIA release", str(r["release"]))

st.subheader("Storage vs 5-year average")
s = v2[["storage"]].dropna()
s = s[s.index >= s.index.max() - pd.Timedelta(days=3 * 365)]
st.line_chart(s)

st.subheader("Forecast vs actual weekly change (walk-forward, no look-ahead)")
f = v2[["change", "r_ridge", "benchmark"]].dropna()
f = f[f.index >= "2023-01-01"].rename(columns={"change": "EIA actual", "r_ridge": "Ridge model",
                                               "benchmark": "5-yr average"})
fig = go.Figure([go.Scatter(x=f.index, y=f[c], name=c) for c in f.columns])
fig.update_layout(yaxis_title="Bcf per week", height=380, margin=dict(t=10))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Accuracy since 2021")
sc = v2[v2.index >= "2021-01-01"].dropna(subset=["change", "r_ridge", "benchmark"])
tbl = pd.DataFrame({m: {"Avg miss (Bcf)": (sc["change"] - sc[c]).abs().mean(),
                        "Worst miss (Bcf)": (sc["change"] - sc[c]).abs().max()}
                    for m, c in [("Ridge model", "r_ridge"), ("5-yr average", "benchmark")]}).T.round(1)
st.dataframe(tbl)
if live is not None:
    st.subheader("Live track record")
    st.dataframe(live)
