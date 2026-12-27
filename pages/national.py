"""National scale: 1/2/5 GW AI fleets and the Turkish system peak."""
import plotly.graph_objects as go
import streamlit as st

from lib import i18n
from lib.data import csv, download, missing
from lib.theme import BEFORE, COST, STRESS, chart, page_header

TR = i18n.lang() == 1
if missing("national_scenario.csv"):
    st.stop()
t_ = csv("national_scenario.csv")
peak = csv("hourly.csv")["load_mwh"].max() if csv("hourly.csv") is not None else None
r5 = t_[t_["fleet_gw"] == t_["fleet_gw"].max()].set_index("case")
saved = r5.loc["baseline", "peak_increase_mw"] - r5.loc["fleet-aware", "peak_increase_mw"]

page_header("🇹🇷 " + i18n.t("national"),
            f"5 GW'lık planlamasız bir YZ filosu Türkiye'nin puantını ~{r5.loc['baseline','peak_increase_mw']/1000:.1f} GW "
            f"artırır; filo farkındalıklı planlama bunun ~{saved/1000:.1f} GW'ını maliyetsiz önler." if TR else
            f"An unscheduled 5 GW AI fleet would push Turkey's peak up by ~{r5.loc['baseline','peak_increase_mw']/1000:.1f} GW; "
            f"fleet-aware scheduling avoids ~{saved/1000:.1f} GW of it at no extra cost.",
            "- The 100 MW data centre is replicated into a fleet that all runs the same schedule.\n"
            "- **Price-taker**: each site optimises as if it alone cannot move the grid. **Fleet-aware**: adds a term "
            "that keeps system load + fleet load from forming a new peak.\n"
            "- First-order estimate: 2025 prices and marginal factors are kept fixed even at GW scale.")

c = st.columns(4)
c[0].metric("2025 Turkish peak", f"{peak:,.0f} MW" if peak else "—")
c[1].metric("5 GW fleet, unscheduled", f"+{r5.loc['baseline','peak_increase_mw']:,.0f} MW",
            f"{int(r5.loc['baseline','hours_above_2025_peak'])} h above record", delta_color="off")
c[2].metric("5 GW fleet, fleet-aware", f"+{r5.loc['fleet-aware','peak_increase_mw']:,.0f} MW",
            f"{-saved:,.0f} MW", delta_color="inverse")
c[3].metric("Fleet share of demand", f"{r5.loc['baseline','fleet_share_of_demand_pct']:.1f}%")

left, right = st.columns(2)
colors = {"baseline": BEFORE, "price-taker": COST, "fleet-aware": STRESS}
with left:
    fig = go.Figure()
    for case, col in colors.items():
        d = t_[t_["case"] == case]
        fig.add_bar(x=[f"{g:g} GW" for g in d["fleet_gw"]], y=d["peak_increase_mw"], name=case, marker_color=col)
    fig.update_layout(title="Added national peak by fleet size", barmode="group", yaxis_title="MW above 2025 peak")
    chart(fig)
with right:
    fig = go.Figure()
    for case, col in colors.items():
        d = t_[t_["case"] == case]
        fig.add_bar(x=[f"{g:g} GW" for g in d["fleet_gw"]], y=d["hours_above_2025_peak"], name=case, marker_color=col)
    fig.update_layout(title="Hours above the 2025 record peak", barmode="group", yaxis_title="hours")
    chart(fig)
st.dataframe(t_.round(2), hide_index=True, width="stretch")
download(t_, "national_scenario.csv")
