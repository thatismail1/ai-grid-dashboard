"""Data-centre load model: interactive bottom-up AI load."""
from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import i18n
from lib.data import csv, download, missing
from lib.theme import WORKLOAD, chart, page_header

TR = i18n.lang() == 1
if missing("hourly.csv"):
    st.stop()

from dc_load_model import CLASSES, DCConfig, build  # noqa: E402


@st.cache_data(show_spinner="Building the load model...")
def run(items):
    cfg = DCConfig(**dict(items))
    g = csv("hourly.csv", time_index=True)
    return build(g.index, cfg).join(g[["load_mwh"]])


page_header("🖥️ " + i18n.t("load"),
            "Bir YZ veri merkezinin saatlik yükü iş yüklerinden aşağıdan yukarı kurulur; yaklaşık %40'ı esnektir."
            if TR else "The hourly load of an AI data centre is built bottom-up from its workloads; about 40% of it "
                       "is flexible.",
            "- Workload demand (BurstGPT trace: real Azure OpenAI traffic) → GPU server utilisation (DGX H100-class, "
            "10.2 kW, 30% idle draw) → IT power → × PUE from 2025 Ankara weather → facility MW.\n"
            "- **Flexible** = load the scheduler can move or trim within an hour: batch work, shorter reasoning, "
            "training power caps.")

with st.sidebar:
    st.subheader("🖥️ " + i18n.t("load"))
    cap = st.slider("Grid connection (MW)", 20, 500, 100, 10)
    shares = {c: st.slider(c.capitalize() + " share", 0.0, 1.0, getattr(DCConfig(), f"{c}_share"), 0.05)
              for c in ["training", "interactive", "reasoning", "batch"]}
if sum(shares.values()) == 0:
    st.error("Give at least one workload a non-zero share.")
    st.stop()
cfg = replace(DCConfig(), capacity_mw=float(cap), **{f"{c}_share": v for c, v in shares.items()})
dc = run(tuple(sorted(cfg.__dict__.items())))

c = st.columns(4)
c[0].metric("Annual energy", f"{dc['facility_mw'].sum() / 1000:,.0f} GWh")
c[1].metric("Share of Turkish demand", f"{dc['facility_mw'].sum() / dc['load_mwh'].sum():.2%}")
c[2].metric("Flexible load (mean)", f"{dc['flex_mw'].mean():.1f} MW",
            f"{dc['flex_mw'].mean() / dc['facility_mw'].mean():.0%} of load", delta_color="off")
c[3].metric("Mean PUE", f"{dc['pue'].mean():.3f}", f"{cap / cfg.design_pue * 1000 / cfg.server_peak_kw * 8:,.0f} GPUs",
            delta_color="off")

start = st.date_input("Week starting", pd.Timestamp("2025-06-02").date(), min_value=dc.index[0].date(),
                      max_value=(dc.index[-1] - pd.Timedelta(days=7)).date())
wk = dc.loc[pd.Timestamp(start, tz="Europe/Istanbul"):].iloc[:168]
fig = go.Figure()
for c_ in CLASSES:
    fig.add_scatter(x=wk.index, y=wk[f"fac_{c_}_mw"], name=c_, stackgroup="a", line=dict(width=0.5, color=WORKLOAD[c_]))
fig.update_layout(title="A week of load by workload (weekends are quieter)", yaxis_title="MW", hovermode="x unified")
chart(fig, 400)

left, right = st.columns(2)
with left:
    day = dc.groupby(dc.index.hour)[[f"fac_{c_}_mw" for c_ in CLASSES]].mean()
    fig = go.Figure()
    for c_ in CLASSES:
        fig.add_scatter(x=day.index, y=day[f"fac_{c_}_mw"], name=c_, stackgroup="a",
                        line=dict(width=0.5, color=WORKLOAD[c_]))
    fig.update_layout(title="Average day: chat peaks in the afternoon", xaxis_title="Hour", yaxis_title="MW")
    chart(fig, 340)
with right:
    prof = csv("burstgpt_profile.csv")
    if prof is not None:
        fig = go.Figure()
        fig.add_scatter(x=prof["hour"], y=prof["conv_shape"], name="chat (scaled 0–1)", line=dict(color=WORKLOAD["interactive"], width=3))
        fig.add_scatter(x=prof["hour"], y=prof["api_rel"] / prof["api_rel"].max(), name="API (relative)",
                        line=dict(color=WORKLOAD["batch"], width=3))
        fig.update_layout(title="BurstGPT: chat follows the working day, API is flatter", xaxis_title="Hour",
                          yaxis_title="relative demand")
        chart(fig, 340)
download(dc.reset_index().rename(columns={"index": "date"}), "dc_load.csv", "Hourly load CSV")
