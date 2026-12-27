"""Energy measurements: local LLM energy per token on a consumer GPU."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import i18n
from lib.data import csv, download, energy_fit, missing
from lib.theme import chart, page_header

TR = i18n.lang() == 1
if missing("energy_measurements.csv"):
    st.stop()
m = csv("energy_measurements.csv")
fit = energy_fit() or {}
meta = fit.pop("_meta", {})

page_header("🔌 " + i18n.t("energy"),
            "LLM enerjisi token sayısıyla neredeyse doğrusal artar; bir çıktı token'ı bir girdi token'ından ~30 kat pahalıdır."
            if TR else "LLM energy grows almost linearly with tokens, and an output token costs ~30× an input token.",
            f"- Measured on **{meta.get('gpu', 'local GPU')}**: GPU board power sampled every 50 ms with NVML while "
            "Ollama generated answers; idle power subtracted. Request sizes sampled from real BurstGPT chat requests.\n"
            "- Scope: GPU only (no CPU, RAM, cooling), consumer card, one request at a time. Use the **slopes** "
            "(how energy scales with tokens), not the absolute values, for data-centre scaling (ML.ENERGY gives "
            "~0.12–0.20 J/token for an 8B model on H100 with batching).")

colors = ["#2563EB", "#F97316", "#16A34A", "#7C3AED"]
fig = go.Figure()
for i, (model, g) in enumerate(m.groupby("model")):
    col = colors[i % len(colors)]
    fig.add_scatter(x=g["out_tokens"], y=g["net_energy_wh"] * 1000, mode="markers", name=model,
                    marker=dict(color=col, size=7, opacity=0.7))
    f = fit.get(model)
    if f:
        x = np.linspace(0, g["out_tokens"].max(), 50)
        y = (f["a_wh"] + f["b_wh_per_in_token"] * g["in_tokens"].mean() + f["c_wh_per_out_token"] * x) * 1000
        fig.add_scatter(x=x, y=y, mode="lines", name=f"{model} fit (R² {f['r2']:.2f})", line=dict(color=col, dash="dash"))
fig.update_layout(title="Energy per request rises linearly with output length", xaxis_title="Output tokens",
                  yaxis_title="Net GPU energy per request (mWh)")
chart(fig, 430)

if fit:
    tbl = pd.DataFrame(fit).T[["j_per_out_token", "b_wh_per_in_token", "c_wh_per_out_token", "r2", "n", "mean_net_wh"]]
    tbl["j_per_in_token"] = tbl["b_wh_per_in_token"].astype(float) * 3600
    tbl = tbl[["j_per_out_token", "j_per_in_token", "r2", "n", "mean_net_wh"]].astype(float).round(4)
    tbl.columns = ["J per output token", "J per input token", "R²", "requests", "mean Wh / request"]
    st.dataframe(tbl, width="stretch")
    download(tbl.reset_index(names="model"), "energy_fit.csv")
download(m, "energy_measurements.csv", "Raw measurements CSV")
