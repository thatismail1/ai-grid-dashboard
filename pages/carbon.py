"""Turkish grid & carbon: average vs marginal emissions, price, demand, best hours."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import i18n
from lib.data import csv, download, missing
from lib.theme import AVERAGE, CARBON, COST, STRESS, chart, page_header

TR = i18n.lang() == 1
if missing("hourly.csv"):
    st.stop()
h = csv("hourly.csv", time_index=True)
bins = csv("mef_bins.csv")
gap = (1 - h["mef"].mean() / h["aef"].mean()) * 100

page_header("🌍 " + i18n.t("carbon"),
            (f"Ek yükün marjinal karbonu ortalamadan %{gap:.0f} düşük; en ucuz, en temiz ve en az stresli saatler farklı."
             if TR else f"Marginal carbon is {gap:.0f}% below average, and the cheapest, cleanest and least-stressed "
                        "hours are different hours."),
            "- **Average (AEF)** = CO₂ of the whole generation mix. **Marginal (MEF)** = CO₂ of the plants that "
            "respond when demand rises (regression of hourly CO₂ changes on dispatchable generation changes, "
            "Siler-Evans et al. 2012), per season × 4-hour block with 95% confidence intervals.\n"
            "- Turkey 2025: lignite and imported coal run flat; dam hydro and gas follow demand.")

c = st.columns(4)
c[0].metric("Mean average factor", f"{h['aef'].mean():.3f} t/MWh")
c[1].metric("Mean marginal factor", f"{h['mef'].mean():.3f} t/MWh", f"{-gap:.0f}% vs average", delta_color="off")
best = pd.DataFrame({k: h.groupby(h.index.date)[c_].idxmin().map(lambda t: t.hour)
                     for k, c_ in [("cost", "ptf"), ("carbon", "mef"), ("stress", "load_mwh")]})
c[2].metric("Typical best hour: cost / carbon / stress",
            " / ".join(f"{int(best[k].mode()[0]):02d}h" for k in ["cost", "carbon", "stress"]))
spread = best.max(axis=1) - best.min(axis=1)
c[3].metric("Days all three within 2 h", f"{(spread <= 2).mean():.1%}")

left, right = st.columns(2)
with left:
    prof = h.groupby(h.index.hour)["aef"].mean()
    fig = go.Figure()
    fig.add_scatter(x=prof.index, y=prof, name="Average (AEF)", line=dict(color=AVERAGE, width=3))
    if bins is not None:
        b = bins.groupby("block")[["mef", "ci_low", "ci_high"]].mean()
        mid = [int(k[:2]) + 1.5 for k in b.index]
        fig.add_scatter(x=mid + mid[::-1], y=list(b["ci_high"]) + list(b["ci_low"])[::-1], fill="toself",
                        fillcolor="rgba(22,163,74,.15)", line=dict(width=0), name="MEF 95% CI", hoverinfo="skip")
        fig.add_scatter(x=mid, y=b["mef"], name="Marginal (MEF)", mode="lines+markers",
                        line=dict(color=CARBON, width=3))
    fig.update_layout(title=f"Marginal carbon is {gap:.0f}% below average", xaxis_title="Hour (Istanbul)",
                      yaxis_title="tCO₂/MWh")
    chart(fig)
with right:
    hm = h.assign(month=h.index.month, hour=h.index.hour).pivot_table(index="month", columns="hour", values="mef")
    fig = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=[pd.Timestamp(2025, m, 1).strftime("%b") for m in hm.index],
                               colorscale="Greens", colorbar=dict(title="tCO₂/MWh")))
    fig.update_layout(title="Marginal carbon by month and hour", xaxis_title="Hour", yaxis=dict(autorange="reversed"))
    chart(fig)

left, right = st.columns(2)
with left:
    pl = h.groupby(h.index.hour)[["ptf", "load_mwh"]].mean()
    fig = go.Figure()
    fig.add_bar(x=pl.index, y=pl["ptf"], name="Price PTF (TRY/MWh)", marker_color=COST, opacity=0.8)
    fig.add_scatter(x=pl.index, y=pl["load_mwh"], name="Demand (MW)", yaxis="y2", line=dict(color=STRESS, width=3))
    fig.update_layout(title="Cheapest at noon (solar), most stressed in the afternoon",
                      yaxis=dict(title="TRY/MWh"), yaxis2=dict(title="MW", overlaying="y", side="right", showgrid=False),
                      xaxis_title="Hour (Istanbul)")
    chart(fig)
with right:
    counts = pd.DataFrame({k: best[k].value_counts().reindex(range(24), fill_value=0) for k in best})
    fig = go.Figure()
    for k, col in [("cost", COST), ("carbon", CARBON), ("stress", STRESS)]:
        fig.add_bar(x=counts.index, y=counts[k], name=f"best for {k}", marker_color=col)
    fig.update_layout(title="The best hour differs by goal (days per hour, 2025)", barmode="group",
                      xaxis_title="Hour (Istanbul)", yaxis_title="days")
    chart(fig)

sens = csv("sensitivity.csv")
if sens is not None:
    st.markdown("#### Emission-factor sensitivity (±15%)")
    st.dataframe(sens.round(3), hide_index=True, width="stretch")
    download(sens, "emission_factor_sensitivity.csv")
if bins is not None:
    with st.expander("Marginal factor by season × 4-hour block"):
        st.dataframe(bins.round(3), hide_index=True, width="stretch")
        download(bins, "mef_bins.csv")
_ = np
