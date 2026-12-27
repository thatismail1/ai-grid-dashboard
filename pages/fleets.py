"""Fleet strategies: from unscheduled to zero overloads, for each 5 GW fleet."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import i18n
from lib.data import FLEETS, csv, download
from lib.grid import GEO_CASES
from lib.theme import chart, page_header

TR = i18n.lang() == 1
STEP_COLORS = ["#94A3B8", "#7C3AED", "#0891B2", "#16A34A"]

rows = []
for f in FLEETS:
    g = csv(f"bilkent_{f}_geo_shift.csv")
    if g is None:
        continue
    for key, case in GEO_CASES.items():
        r = g[g["case"] == case]
        if not r.empty:
            rows.append({"fleet": f, "strategy": key, **r.iloc[0].to_dict()})
if not rows:
    st.info("Run `python geo_scheduler.py --model bilkent --fleet <fleet>` for each fleet first.")
    st.stop()
t_ = pd.DataFrame(rows)
bat = csv("battery_sizing.csv")
bat = bat[(bat["model"] == "bilkent") & (bat["site"] == "TOTAL")].set_index("fleet") if bat is not None else None

page_header("🏭 " + i18n.t("fleets"),
            "Her adım aşırı yükü azaltır; optimal (MILP) yerleşim tek başına aşırı yükü tamamen ortadan kaldırır."
            if TR else "Each step removes more overload; optimal (MILP) siting alone removes all of it.",
            "- Same 5 GW, five ways to place it: **west-heavy** (4 GW in Istanbul/Ankara/İzmir), **mixed** "
            "(3 GW west, 2 GW east), **hosting-based** (greedy siting), **optimal** (MILP siting, lowest peak line loading), **N-1-aware** (MILP that also adds "
            "no new violations when one line fails).\n"
            "- Strategies add up: location-aware scheduling (uses line-flow forecasts, simulated here) → moving batch/training "
            "between sites → routing user requests between sites → a battery for whatever is left.\n"
            "- Bilkent 116-node grid, full year 2025, day-ahead forecasts, each site with its own weather.")

metric = st.radio("Show", ["overload_mwh", "hours_any_line_over_100", "hours_any_line_over_90"], horizontal=True,
                  format_func={"overload_mwh": "Overload energy (MWh)", "hours_any_line_over_100": "Overloaded hours",
                               "hours_any_line_over_90": "Hours above 90%"}.get)
fig = go.Figure()
for i, key in enumerate(GEO_CASES):
    d = t_[t_["strategy"] == key]
    fig.add_bar(x=[i18n.fleet(f) for f in d["fleet"]], y=d[metric], name=i18n.strategy(key), marker_color=STEP_COLORS[i])
fig.update_layout(title="Grid-aware siting matters most; scheduling and routing clear most of the rest",
                  barmode="group", yaxis_title=metric.replace("_", " "))
chart(fig, 420)

c = st.columns(len(FLEETS))
for col, f in zip(c, FLEETS):
    with col:
        d = t_[t_["fleet"] == f].set_index("strategy")
        if "unscheduled" not in d.index or "request-routing" not in d.index:
            continue
        st.markdown(f"**{i18n.fleet(f)}**")
        before, after = d.loc["unscheduled", "overload_mwh"], d.loc["request-routing", "overload_mwh"]
        st.metric("Overload energy", f"{after:,.0f} MWh",
                  f"{(after / before - 1) * 100:+.0f}%" if before > 0 else None, delta_color="inverse")
        if bat is not None and f in bat.index:
            b = bat.loc[f]
            st.metric("Battery for zero overload", "None ✅" if b["battery_mw"] < 1 else f"{b['battery_mw']:,.0f} MW",
                      None if b["battery_mw"] < 1 else f"{b['battery_mwh']:,.0f} MWh", delta_color="off")
        st.metric("Cost / CO₂", f"{d.loc['request-routing','cost_chg_pct']:+.1f}% / "
                                f"{d.loc['request-routing','co2_marginal_chg_pct']:+.1f}%",
                  help="Reasoning may be shortened by up to 50%.")
        eq = csv(f"equal_service_{f}.csv")
        if eq is not None:
            e = eq[eq["case"].str.startswith("equal service")].iloc[0]
            st.metric("Cost / CO₂, same AI service", f"{e['cost_chg_pct']:+.1f}% / {e['co2_marginal_chg_pct']:+.1f}%",
                      help="No reasoning is shortened. Overload energy in this case: "
                           f"{e['overload_mwh']:,.0f} MWh.")

show = t_[["fleet", "strategy", "hours_any_line_over_100", "overload_mwh", "hours_any_line_over_90",
           "max_line_loading_pct", "cost_chg_pct", "co2_marginal_chg_pct", "system_peak_add_mw"]]
st.dataframe(show.round(2), hide_index=True, width="stretch")
download(show, "fleet_strategies.csv")
if bat is not None:
    with st.expander("Battery sizing (Bilkent model)"):
        full = csv("battery_sizing.csv")
        full = full[full["model"] == "bilkent"]
        st.dataframe(full.round(1), hide_index=True, width="stretch")
        download(full, "battery_sizing.csv")
