"""Scheduler lab: balance cost, marginal carbon and grid stress with adjustable weights."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import i18n
from lib.data import RAW, csv, download, missing
from lib.theme import AFTER, BEFORE, CARBON, COST, STRESS, chart, page_header

TR = i18n.lang() == 1
if missing("hourly.csv"):
    st.stop()

from dc_load_model import DCConfig, build  # noqa: E402
from scheduler import evaluate, metrics, schedule  # noqa: E402


@st.cache_data(show_spinner=False)
def base_frame():
    g = csv("hourly.csv", time_index=True)
    dc = build(g.index, DCConfig())
    df = dc.join(g[["ptf", "mef", "aef", "load_mwh"]]).dropna(subset=["ptf", "mef", "aef"])
    plan = sorted(RAW.glob("load-plan_*.csv"))
    if plan:
        lp = pd.read_csv(plan[-1])
        lp.index = pd.to_datetime(lp["date"], utc=True).dt.tz_convert("Europe/Istanbul")
        df["load_plan"] = pd.to_numeric(lp["lep"], errors="coerce").reindex(df.index)
    return df


@st.cache_data(show_spinner="Optimising the schedule (one linear program per week)...")
def run(weights, carbon, foresight, shift_only, cap_peak, start, end):
    df = base_frame()
    df = df[(df.index.date >= start) & (df.index.date <= end)]
    s = schedule(df, DCConfig(), weights, carbon, foresight, shift_only, df["facility_mw"].max() if cap_peak else None)
    base = metrics(df, "facility_mw")
    return s, evaluate(s, base), base


page_header("🎛️ " + i18n.t("scheduler"),
            "Ağırlıkları değiştirin: tek hedefe göre planlamak diğerlerine zarar verir; dengeli ağırlıklar üçünü de iyileştirir."
            if TR else "Move the weights: optimising one goal hurts the others; balanced weights improve all three.",
            "- The scheduler moves batch work (same day), slows training (same week, ≤ 30%) and shortens reasoning "
            "(≤ 50%, with a quality penalty). Chat requests are never moved.\n"
            "- Signals are scaled 0–1: **cost** = day-ahead price (PTF), **carbon** = marginal or average emission "
            "factor, **stress** = Turkish demand.\n"
            "- *Day-ahead forecast* uses only what an operator knows the day before (PTF, EPİAŞ load forecast).")

with st.sidebar:
    st.subheader("🎛️ " + i18n.t("scheduler"))
    wc = st.slider("Cost weight", 0.0, 1.0, 0.4, 0.05)
    we = st.slider("Carbon weight", 0.0, 1.0, 0.3, 0.05)
    ws = st.slider("Grid-stress weight", 0.0, 1.0, 0.3, 0.05)
    tot = wc + we + ws or 1.0
    weights = (wc / tot, we / tot, ws / tot)
    st.caption(f"Normalised {weights[0]:.2f} / {weights[1]:.2f} / {weights[2]:.2f} · recommended 0.40 / 0.30 / 0.30")
    carbon = st.radio("Carbon signal", ["mef", "aef"], format_func=lambda v: "Marginal (MEF)" if v == "mef" else "Average (AEF)")
    foresight = st.radio("Information", ["forecast", "perfect"],
                         format_func=lambda v: "Day-ahead forecast" if v == "forecast" else "Perfect foresight")
    shift_only = st.toggle("Shift work only (no shorter reasoning)")
    cap_peak = st.toggle("Never exceed the baseline peak", True)
    df_all = base_frame()
    period = st.date_input("Period", (pd.Timestamp("2025-06-01").date(), pd.Timestamp("2025-06-30").date()),
                           min_value=df_all.index[0].date(), max_value=df_all.index[-1].date())
    start, end = period if isinstance(period, tuple) and len(period) == 2 else (df_all.index[0].date(), df_all.index[-1].date())
    st.caption("A month solves in seconds; the full year takes about a minute.")

if carbon == "aef":
    st.warning("**Average carbon misleads.** It describes the whole mix, not the plants that respond to extra load. "
               "In the full-year results, scheduling on average carbon cut *booked* CO₂ by 2.7% but *real* (marginal) "
               "CO₂ by only 1%, and raised grid stress by 6%." if not TR else
               "**Ortalama karbon yanıltır.** Tam yıl sonuçlarında ortalama karbona göre planlama, kâğıt üzerindeki CO₂'yi "
               "%2,7 ama gerçek (marjinal) CO₂'yi yalnızca %1 azalttı ve şebeke stresini %6 artırdı.")

s, res, base = run(weights, carbon, foresight, shift_only, cap_peak, start, end)
c = st.columns(5)
c[0].metric("Cost", f"{res['cost_mtry']:,.1f} M TRY", f"{res['cost_chg_pct']:+.1f}%", delta_color="inverse")
c[1].metric("CO₂ (marginal)", f"{res['co2_marginal_kt']:,.1f} kt", f"{res['co2_marginal_chg_pct']:+.1f}%", delta_color="inverse")
c[2].metric("CO₂ (average)", f"{res['co2_average_kt']:,.1f} kt", f"{res['co2_average_chg_pct']:+.1f}%", delta_color="inverse")
c[3].metric("Peak coincidence", f"{res['mw_in_top100_stress_hours']:,.1f} MW", f"{res['stress_chg_pct']:+.1f}%",
            delta_color="inverse", help="Data-centre MW during the 100 highest-demand hours of the Turkish system.")
c[4].metric("Energy", f"{res['energy_gwh']:,.1f} GWh", f"{res['energy_chg_pct']:+.1f}%", delta_color="inverse")
st.caption(f"{start} → {end} · reasoning shortened {res['reasoning_cut_pct']:.1f}% · peak {res['peak_mw']:.1f} MW "
           f"(baseline {base['peak_mw']:.1f})")

left, right = st.columns([3, 2])
with left:
    days = st.slider("Days shown", 1, 31, 7)
    w = s.iloc[:days * 24]
    fig = go.Figure()
    fig.add_scatter(x=w.index, y=w["facility_mw"], name="before", line=dict(color=BEFORE, dash="dot"))
    fig.add_scatter(x=w.index, y=w["sched_facility_mw"], name="after", line=dict(color=AFTER, width=3))
    fig.add_scatter(x=w.index, y=w["ptf"], name="price", yaxis="y2", line=dict(color=COST, width=1), opacity=0.5)
    fig.update_layout(title="Work moves to cheaper, cleaner, less-stressed hours", yaxis_title="MW",
                      yaxis2=dict(title="TRY/MWh", overlaying="y", side="right", showgrid=False), hovermode="x unified")
    chart(fig, 380)
    day = s.groupby(s.index.hour)[["facility_mw", "sched_facility_mw"]].mean()
    fig = go.Figure()
    fig.add_bar(x=day.index, y=day["facility_mw"], name="before", marker_color=BEFORE)
    fig.add_bar(x=day.index, y=day["sched_facility_mw"], name="after", marker_color=AFTER)
    fig.update_layout(title="Average day before and after", barmode="group", xaxis_title="Hour", yaxis_title="MW")
    chart(fig, 300)
with right:
    t_ = csv("weight_search.csv")
    if t_ is not None:
        fig = go.Figure()
        par = t_[t_["pareto"]] if "pareto" in t_ else t_
        fig.add_scatter(x=-t_["co2_marginal_chg_pct"], y=-t_["stress_chg_pct"], mode="markers", name="weightings",
                        marker=dict(color=-t_["cost_chg_pct"], colorscale="Oranges", size=9,
                                    colorbar=dict(title="cost cut %", len=0.6),
                                    line=dict(width=np.where(t_.get("pareto", False), 1.5, 0), color="#0F172A")),
                        text=[f"cost {a:.1f} · carbon {b:.1f} · stress {c_:.1f}" for a, b, c_ in
                              zip(t_["w_cost"], t_["w_carbon"], t_["w_stress"])],
                        hovertemplate="%{text}<br>CO₂ cut %{x:.2f}%<br>stress cut %{y:.2f}%<extra></extra>")
        fig.add_scatter(x=[-res["co2_marginal_chg_pct"]], y=[-res["stress_chg_pct"]], mode="markers", name="your setting",
                        marker=dict(symbol="star", size=20, color="#DC2626"))
        fig.update_layout(title="Trade-off map: no weighting wins everything", xaxis_title="Marginal CO₂ cut (%)",
                          yaxis_title="Peak-coincidence cut (%)", legend=dict(y=-0.25, yanchor="top"))
        chart(fig, 520)
        st.caption("Dots: full-year runs of 66 weightings (outlined = Pareto-optimal). Star: your setting for the "
                   "selected period.")
        download(par, "pareto_weightings.csv", "Pareto table CSV")

comp = csv("scheduler_comparison.csv")
if comp is not None:
    with st.expander("Full-year strategy comparison"):
        cols = ["run", "foresight", "mode", "cost_chg_pct", "co2_marginal_chg_pct", "co2_average_chg_pct",
                "stress_chg_pct", "energy_chg_pct"]
        st.dataframe(comp[cols].round(2), hide_index=True, width="stretch")
        download(comp, "scheduler_comparison.csv")
_ = (CARBON, STRESS)
