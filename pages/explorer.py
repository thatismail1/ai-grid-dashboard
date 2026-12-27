"""Grid Explorer: interactive map of the Turkish 400 kV grid and AI data-centre fleets."""
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from lib import i18n
from lib.data import FLEETS, STRATEGIES, csv, download
from lib.grid import (battery_for, custom_scheduled, fleet_cost_co2, fleet_flows, grid, no_ai_flows,
                      preset_sites, unscheduled_sites)
from lib.i18n import t
from lib.theme import (BEFORE, AFTER, FUEL, REGION, STRESS, WEST_SITES, chart, hosting_rgb, legend, load_rgb,
                       page_header)

TR = i18n.lang() == 1
gr = grid()
if gr is None:
    st.info("Grid model not found. Run `python build_bilkent_network.py` first.")
    st.stop()
hosting = csv("hosting_capacity.csv")
T = len(gr.df)
times = gr.df.index

# ---------------------------------------------------------------- guided tour presets
TOUR = [
    dict(fleet="west-heavy", strategy="unscheduled", layers=["lines", "nodes"], view="now", hour=None, dcs=False,
         en="**1 · Turkey's 400 kV grid.** 116 substations and 189 lines (Bilkent model). Node size = share of "
            "national demand: Istanbul, Ankara, İzmir and Bursa dominate.",
         tr="**1 · Türkiye'nin 400 kV şebekesi.** 116 trafo merkezi ve 189 hat (Bilkent modeli). Düğüm boyutu = "
            "ulusal talepteki pay: İstanbul, Ankara, İzmir ve Bursa öne çıkıyor."),
    dict(fleet="west-heavy", strategy="unscheduled", layers=["nodes"], view="now", hour=None, dcs=False,
         en="**2 · Where can AI connect?** Colour = AI hosting capacity with zero overloads all year. Lines may "
            "use 90% of their rating. Istanbul nodes take ~50–250 MW (red); the best nodes over 2 GW (green).",
         tr="**2 · Yapay zekâ nereye bağlanabilir?** Renk = yıl boyu aşırı yük olmadan barındırma kapasitesi (hatlar "
            "kapasitenin %90'ına kadar). İstanbul ~50–250 MW (kırmızı); en iyi düğümler 2 GW üzeri (yeşil)."),
    dict(fleet="west-heavy", strategy="unscheduled", layers=["lines", "dcs"], view="now", hour="worst", dcs=True,
         en="**3 · 5 GW in the west, unscheduled.** At the worst hour of 2025, lines around Istanbul and Marmara "
            "turn red: 141 overloaded hours per year.",
         tr="**3 · Batıda 5 GW, planlamasız.** 2025'in en kötü saatinde İstanbul ve Marmara çevresindeki hatlar "
            "kırmızıya dönüyor: yılda 141 aşırı yüklü saat."),
    dict(fleet="west-heavy", strategy="request-routing", layers=["lines", "dcs"], view="now", hour="worst_prev",
         dcs=True,
         en="**4 · Same fleet, grid-aware.** Location-aware scheduling + routing user requests between sites: "
            "overload energy falls by ~90%, at −3.4% cost and −4.3% CO₂ (−1.7% and −2.7% if no reasoning is shortened).",
         tr="**4 · Aynı filo, şebeke farkındalıklı.** Konum farkındalıklı planlama + istek yönlendirme: aşırı yük "
            "enerjisi ~%90 düşüyor; maliyet −%3,4, CO₂ −%4,3 (akıl yürütme kısaltılmazsa −%1,7 ve −%2,7)."),
    dict(fleet="hosting-based", strategy="location-aware", layers=["lines", "dcs", "nodes"], view="max", hour="worst",
         dcs=True,
         en="**5 · Sited with grid information.** A siting algorithm places 5 GW jointly on 12 sites where the grid "
            "has room (Elazığ, Şırnak, Antalya, Muğla, Sinop, …): with scheduling, zero overload energy all year, "
            "no new lines, no battery — even with a 10% security margin.",
         tr="**5 · Şebeke bilgisiyle yerleşim.** Yerleşim algoritması 5 GW'ı şebekede yer olan 12 sahaya birlikte "
            "dağıtır (Elazığ, Şırnak, Antalya, Muğla, Sinop, …): planlamayla yıl boyu sıfır aşırı yük enerjisi, "
            "yeni hat yok, batarya yok — %10 güvenlik payıyla bile."),
]


def apply_tour(step):
    p = TOUR[step]
    st.session_state.update({"fleet": p["fleet"], "strategy": p["strategy"], "view": p["view"],
                             "lay_lines": "lines" in p["layers"], "lay_nodes": "nodes" in p["layers"],
                             "lay_dcs": p["dcs"], "lay_gen": False, "lay_heat": False, "tour_step": step,
                             "tour_hour": p["hour"], "compare": False})


def start_tour():
    apply_tour(0)


for k, v in {"fleet": "west-heavy", "strategy": "unscheduled", "view": "now", "lay_lines": True, "lay_nodes": True,
             "lay_dcs": True, "lay_gen": False, "lay_heat": False, "hour": 4900, "playing": False,
             "tour_step": None, "tour_hour": None, "compare": False, "map_style": "light", "zoom_line": None}.items():
    st.session_state.setdefault(k, v)

# ---------------------------------------------------------------- sidebar controls
with st.sidebar:
    st.subheader("🗺️ " + t("explorer"))
    st.button(t("tour"), on_click=start_tour, width="stretch")
    st.selectbox(t("fleet"), FLEETS + ["custom"], key="fleet", format_func=i18n.fleet)
    custom = {}
    if st.session_state.fleet == "custom":
        names = sorted(gr.buses["name"])
        default = [n for n in ["DIYARBAKIR_Kayapinar", "ELAZIG_Keban", "ANKARA_Kecioren"] if n in names]
        chosen = st.multiselect("Sites (grid nodes)" if not TR else "Sahalar (şebeke düğümleri)", names,
                                default=default, key="custom_nodes")
        cap = hosting.set_index("node")["hosting_mw"] if hosting is not None else pd.Series(dtype=float)
        for n in chosen:
            custom[n] = st.number_input(f"{n} (GW)", 0.0, 5.0, 1.0, 0.1, key=f"gw_{n}")
            if n in cap and custom[n] * 1000 > cap[n]:
                st.warning(f"{n}: {custom[n]:.1f} GW > hosting capacity {cap[n]:,.0f} MW")
        st.caption(f"Total: **{sum(custom.values()):.1f} GW**")
    st.selectbox(t("strategy"), STRATEGIES, key="strategy", format_func=i18n.strategy)

    st.markdown(f"**{t('layers')}**")
    st.checkbox(t("lines"), key="lay_lines")
    st.checkbox(t("nodes"), key="lay_nodes")
    st.checkbox(t("dcs"), key="lay_dcs")
    st.checkbox(t("gen"), key="lay_gen")
    st.checkbox(t("heat"), key="lay_heat")
    st.radio(t("view"), ["now", "max", "h90"], key="view", horizontal=False,
             format_func=lambda v: {"now": t("now"), "max": t("worst"), "h90": t("h90")}[v])
    st.radio(t("style"), ["light", "dark"], key="map_style", horizontal=True)
    st.toggle(t("compare"), key="compare")
    if st.session_state.compare:
        st.selectbox("B: " + t("fleet"), FLEETS, index=2, key="fleet_b", format_func=i18n.fleet)
        st.selectbox("B: " + t("strategy"), STRATEGIES, index=1, key="strategy_b", format_func=i18n.strategy)


# ---------------------------------------------------------------- fleet data
def fleet_data(fleet, strategy):
    """Hourly site MW (full year) for a fleet/strategy; custom scheduled runs cover one week."""
    if fleet == "custom":
        if not custom:
            return None, "Pick at least one site."
        base = unscheduled_sites(custom, gr)
        if strategy == "unscheduled":
            return base, None
        start = times[st.session_state.hour].normalize() - pd.Timedelta(days=times[st.session_state.hour].dayofweek)
        week = custom_scheduled(tuple(sorted(custom.items())), strategy, str(start.date()))
        out = base.copy()
        out.loc[week.index, week.columns] = week.values
        return out, "Custom fleets are scheduled for the selected week only; other hours are unscheduled."
    sites = preset_sites(fleet, strategy, gr)
    if sites is None:
        return None, "Run `python app_precompute.py` to create the scheduled site loads."
    return sites.reindex(times).ffill(), None


sites_a, note_a = fleet_data(st.session_state.fleet, st.session_state.strategy)

# tour hour targets
if st.session_state.tour_hour and sites_a is not None:
    if st.session_state.tour_hour in ("worst", "worst_prev"):
        ref = sites_a if st.session_state.tour_hour == "worst" else \
            preset_sites(st.session_state.fleet, "unscheduled", gr).reindex(times)
        st.session_state.hour = fleet_flows(ref)[2]["worst_hour"]
    st.session_state.tour_hour = None

# play: advance one hour per rerun within the current day
if st.session_state.playing:
    h = st.session_state.hour + 1
    if h % 24 == 0 or h >= T:
        st.session_state.playing = False
    else:
        st.session_state.hour = h

# ---------------------------------------------------------------- header
page_header("🗺️ " + t("explorer"),
            "Bir yapay zekâ filosunu Türkiye şebekesine yerleştirin ve hatların hangi saatlerde zorlandığını görün."
            if TR else "Place an AI data-centre fleet on Turkey's 400 kV grid and see which lines it stresses, "
                       "hour by hour, and how grid-aware siting and scheduling remove the overloads.",
            "- **Lines**: colour = loading as % of the planning limit (90% of thermal rating, a security margin): "
            "grey < 70%, yellow 70–90%, orange 90–100%, red = over the limit (overloaded).\n"
            "- **Nodes**: colour = how much AI load the node can host with no overload all year.\n"
            "- **Columns**: the fleet's data centres; height = GW.\n"
            "- Use the **hour slider** or **▶ Play** to watch a day; switch the line colour to *annual max* "
            "or *hours over 90%* for the whole-year picture. Hover anything for details.")

def _end_tour():
    st.session_state.tour_step = None


if st.session_state.tour_step is not None:
    import re
    step = st.session_state.tour_step
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: f"<b>{m.group(1)}</b>", TOUR[step]["tr" if TR else "en"])
    st.markdown(f"<div class='tour'>{text}</div>", unsafe_allow_html=True)
    c1, c2, c3, _ = st.columns([1, 1, 1, 5])
    c1.button("◀", disabled=step == 0, on_click=apply_tour, args=(step - 1,), key="tour_prev")
    c2.button("▶", disabled=step == len(TOUR) - 1, on_click=apply_tour, args=(step + 1,), key="tour_next")
    c3.button("✕", on_click=_end_tour, key="tour_end")

if sites_a is None:
    st.info(note_a)
    st.stop()
if note_a:
    st.caption("ℹ️ " + note_a)

# ---------------------------------------------------------------- time controls
tc1, tc2, tc3 = st.columns([5, 1.2, 1.4])
with tc1:
    st.slider(t("hour"), 0, T - 1, key="hour", disabled=st.session_state.view != "now")
hr = st.session_state.hour
def _play():
    st.session_state.hour = st.session_state.hour - st.session_state.hour % 24
    st.session_state.playing = True


def _stop():
    st.session_state.playing = False


def _worst():
    st.session_state.hour = fleet_flows(sites_a)[2]["worst_hour"]
    st.session_state.view = "now"


with tc2:
    st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if not st.session_state.playing:
        st.button(t("play"), width="stretch", disabled=st.session_state.view != "now", on_click=_play)
    else:
        st.button(t("stop"), width="stretch", on_click=_stop)
with tc3:
    st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    st.button("⚠ worst hour" if not TR else "⚠ en kötü saat", width="stretch", on_click=_worst)
st.caption(f"🕒 **{times[hr]:%A %d %B %Y, %H:00}** (Istanbul) · "
           f"Turkish demand {gr.df['load_mwh'].iloc[hr]:,.0f} MW · price {gr.df['ptf'].iloc[hr]:,.0f} TRY/MWh")


# ---------------------------------------------------------------- map building
def build_deck(sites, label):
    load, stats, summary = fleet_flows(sites)
    view = st.session_state.view
    lines = stats.copy()
    lines["now_pct"] = load[hr]
    metric = {"now": lines["now_pct"], "max": lines["max_loading_pct"],
              "h90": np.where(lines["hours_over_90"] > 0, 70 + lines["hours_over_90"] / 10, 0)}[view]
    lines["color"] = [load_rgb(v) + [235] for v in metric]
    lines["lw"] = 1 + lines["rating_mw"] / 700 + np.where(metric >= 90, 2.5, 0)
    lines["tip"] = [f"<b>{r['from']} – {r['to']}</b><br/>Limit {r['rating_mw']:,.0f} MW"
                    f"{' (calibrated)' if r['calibrated'] else ''} · thermal rating {r['original_rating_mw']:,.0f} MW"
                    f"<br/>Loading now {r['now_pct']:.0f}% of limit"
                    f"<br/>Max loading {r['max_loading_pct']:.0f}%<br/>Hours &gt;90%: {r['hours_over_90']} · "
                    f"&gt;100%: {r['hours_over_100']}" for _, r in lines.iterrows()]
    layers = []
    if st.session_state.lay_heat:
        if hosting is not None:
            layers.append(pdk.Layer("HeatmapLayer", hosting, get_position="[lon, lat]", get_weight="hosting_mw",
                                    radius_pixels=60, opacity=0.35))
    if st.session_state.lay_lines:
        layers.append(pdk.Layer("LineLayer", lines, get_source_position="[from_lon, from_lat]",
                                get_target_position="[to_lon, to_lat]", get_color="color", get_width="lw",
                                width_units="'pixels'", pickable=True, auto_highlight=True))
    if st.session_state.lay_nodes:
        nodes = gr.buses.merge(hosting, left_on="name", right_on="node", how="left", suffixes=("", "_h")) \
            if hosting is not None else gr.buses.assign(hosting_mw=np.nan)
        nodes["color"] = [hosting_rgb(v) + [220] if pd.notna(v) else [148, 163, 184, 200] for v in nodes["hosting_mw"]]
        nodes["rad"] = 6000 + nodes["load_weight"] * 600_000
        nodes["tip"] = [f"<b>{r['name']}</b><br/>AI hosting capacity: {r['hosting_mw']:,.0f} MW"
                        f"<br/>Binding line: {r['binding_line']}<br/>Mean temp {r['mean_temp_c']:.1f} °C · "
                        f"PUE {r['mean_pue']:.3f}<br/>Demand share {r['load_weight']:.1%}"
                        if pd.notna(r["hosting_mw"]) else f"<b>{r['name']}</b>" for _, r in nodes.iterrows()]
        layers.append(pdk.Layer("ScatterplotLayer", nodes, get_position="[lon, lat]", get_fill_color="color",
                                get_radius="rad", radius_min_pixels=3, radius_max_pixels=18, pickable=True,
                                stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1))
    if st.session_state.lay_gen:
        g = gr.plants.groupby(["bus", "fuel"])["mw"].sum().reset_index()
        dom = g.sort_values("mw").groupby("bus").tail(1).set_index("bus")
        tot = g.groupby("bus")["mw"].sum()
        gen = gr.buses.set_index("bus").join(dom).join(tot.rename("total_mw")).dropna(subset=["fuel"]).reset_index()
        gen["color"] = [[int(FUEL.get(f, "#64748B")[i:i + 2], 16) for i in (1, 3, 5)] + [210] for f in gen["fuel"]]
        gen["tip"] = [f"<b>{r['name']}</b><br/>Generation {r['total_mw']:,.0f} MW<br/>Largest: {r['fuel']}"
                      for _, r in gen.iterrows()]
        layers.append(pdk.Layer("ScatterplotLayer", gen, get_position="[lon, lat]", get_fill_color="color",
                                get_radius="total_mw * 12", radius_min_pixels=2, radius_max_pixels=22,
                                pickable=True, opacity=0.7))
    if st.session_state.lay_dcs:
        cost, co2 = fleet_cost_co2(st.session_state.fleet, st.session_state.strategy) \
            if label == "A" and st.session_state.fleet != "custom" else (None, None)
        dc = []
        for s in sites.columns:
            la, lo = gr.latlon(s)
            gw = sites[s].max() / 1000
            west = s in WEST_SITES or lo < 33.5
            dc.append({"site": s, "lat": la, "lon": lo, "gw": gw, "mw_now": sites[s].iloc[hr],
                       "gwh": sites[s].sum() / 1000, "color": [int(REGION["west" if west else "east"][i:i + 2], 16)
                                                                for i in (1, 3, 5)] + [230],
                       "label": f"{s.split(' (')[0]} {gw:.1f} GW"})
        dc = pd.DataFrame(dc)
        dc["tip"] = [f"<b>{r.site}</b><br/>Peak {r.gw:.2f} GW · {r.gwh:,.0f} GWh/yr<br/>Now {r.mw_now:,.0f} MW"
                     + (f"<br/>Fleet cost {cost:+.1f}% · CO₂ {co2:+.1f}%" if cost is not None else "")
                     for r in dc.itertuples()]
        layers.append(pdk.Layer("ColumnLayer", dc, get_position="[lon, lat]", get_elevation="mw_now",
                                elevation_scale=70, radius=14000, get_fill_color="color", pickable=True,
                                auto_highlight=True))
    vs = pdk.ViewState(latitude=38.9, longitude=35.3, zoom=5.4, pitch=35 if st.session_state.lay_dcs else 0)
    if st.session_state.zoom_line is not None:
        r = lines.iloc[st.session_state.zoom_line]
        vs = pdk.ViewState(latitude=(r.from_lat + r.to_lat) / 2, longitude=(r.from_lon + r.to_lon) / 2, zoom=7.2,
                           pitch=30)
    style = {"light": "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
             "dark": "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"}[st.session_state.map_style]
    deck = pdk.Deck(layers=layers, initial_view_state=vs, map_style=style, map_provider="carto",
                    tooltip={"html": "{tip}", "style": {"fontSize": "12px"}})
    return deck, lines, summary


def kpis(sites, summary, fleet, strategy):
    import geo_scheduler as G
    gw = sum(custom.values()) if fleet == "custom" else sum(G.FLEETS[fleet].values())
    bat = battery_for(fleet) if fleet != "custom" and strategy == "request-routing" else None
    cost, co2 = fleet_cost_co2(fleet, strategy) if fleet != "custom" else (None, None)
    base = fleet_flows(preset_sites(fleet, "unscheduled", gr).reindex(times))[2] if fleet != "custom" else None
    c = st.columns(3) + st.columns(3)
    c[0].metric(t("total_gw"), f"{gw:.1f} GW", help="Installed size; peak draw is lower because servers are "
                "rarely all at full power.")
    d_h = summary["overload_hours"] - base["overload_hours"] if base and strategy != "unscheduled" else None
    c[1].metric(t("overload_h"), f"{summary['overload_hours']}", f"{d_h:+d} h" if d_h is not None else None,
                delta_color="inverse")
    d_e = (summary["overload_mwh"] / base["overload_mwh"] - 1) * 100 if base and base["overload_mwh"] > 0 \
        and strategy != "unscheduled" else None
    c[2].metric(t("overload_mwh"), f"{summary['overload_mwh']:,.0f} MWh", f"{d_e:+.0f}%" if d_e is not None else None,
                delta_color="inverse")
    c[3].metric(t("max_load"), f"{summary['max_loading']:.1f}%")
    if summary["overload_mwh"] < 1:
        c[4].metric(t("battery"), "None ✅" if not TR else "Yok ✅")
    elif bat:
        c[4].metric(t("battery"), f"{bat[0]:,.0f} MW", f"{bat[1]:,.0f} MWh", delta_color="off")
    else:
        c[4].metric(t("battery"), "—", help="Battery sizing exists for the request-routing strategy of preset fleets.")
    c[5].metric(t("cost_co2"), "baseline" if strategy == "unscheduled" else
                (f"{cost:+.1f}% / {co2:+.1f}%" if cost is not None else "—"),
                help="Change in fleet electricity cost and marginal CO₂ vs unscheduled, full year 2025. "
                     "Reasoning may be shortened by up to 50%.")


LEG = [(load_rgb(50), "< 70%"), (load_rgb(80), "70–90%"), (load_rgb(95), "90–100%"), (load_rgb(120), "> 100%"),
       (hosting_rgb(150), "node: low hosting"), (hosting_rgb(2500), "node: high hosting"),
       (REGION["west"], "DC west"), (REGION["east"], "DC east")]

if not st.session_state.compare:
    deck, lines, summary = build_deck(sites_a, "A")
    kpis(sites_a, summary, st.session_state.fleet, st.session_state.strategy)
    st.pydeck_chart(deck, height=650, width="stretch")
    legend(LEG)
else:
    sites_b, note_b = fleet_data(st.session_state.fleet_b, st.session_state.strategy_b)
    ca, cb = st.columns(2)
    with ca:
        st.markdown(f"**A · {i18n.fleet(st.session_state.fleet)} · {i18n.strategy(st.session_state.strategy)}**")
        deck, lines, summary = build_deck(sites_a, "A")
        st.pydeck_chart(deck, height=520, width="stretch")
        st.caption(f"{summary['overload_hours']} overloaded h · {summary['overload_mwh']:,.0f} MWh · "
                   f"max {summary['max_loading']:.1f}%")
    with cb:
        st.markdown(f"**B · {i18n.fleet(st.session_state.fleet_b)} · {i18n.strategy(st.session_state.strategy_b)}**")
        deck_b, _, summary_b = build_deck(sites_b, "B")
        st.pydeck_chart(deck_b, height=520, width="stretch")
        st.caption(f"{summary_b['overload_hours']} overloaded h · {summary_b['overload_mwh']:,.0f} MWh · "
                   f"max {summary_b['max_loading']:.1f}%")
    legend(LEG)

# ---------------------------------------------------------------- stressed lines + detail chart
left, right = st.columns([5, 4])
with left:
    st.subheader(t("stressed"))
    top = lines.nlargest(10, "max_loading_pct")[["line", "from", "to", "rating_mw", "now_pct", "max_loading_pct",
                                                 "hours_over_90", "hours_over_100", "overload_mwh"]]
    show = top.rename(columns={"rating_mw": "limit MW", "now_pct": "now %", "max_loading_pct": "max %",
                               "hours_over_90": "h >90%", "hours_over_100": "h >100%", "overload_mwh": "overload MWh"})
    ev = st.dataframe(show.drop(columns="line").round(0), hide_index=True, width="stretch", on_select="rerun",
                      selection_mode="single-row", key="line_table")
    sel = ev.selection.rows if ev and ev.selection else []
    new_zoom = int(top.iloc[sel[0]]["line"]) if sel else None
    if new_zoom != st.session_state.zoom_line:
        st.session_state.zoom_line = new_zoom
        st.rerun()
    c1, c2 = st.columns(2)
    with c1:
        download(lines.drop(columns=["color", "lw", "tip"]), "line_stats.csv", "All lines CSV")
    with c2:
        if st.session_state.zoom_line is not None and st.button("Reset map view" if not TR else "Haritayı sıfırla"):
            st.session_state.zoom_line = None
            st.rerun()
with right:
    st.subheader("Detail" if not TR else "Ayrıntı")
    target = st.selectbox("Show" if not TR else "Göster",
                          ["line"] + list(sites_a.columns),
                          format_func=lambda v: ("Selected / most stressed line" if not TR else "Seçili / en zorlanan hat")
                          if v == "line" else f"Site: {v}")
    load, _, _ = fleet_flows(sites_a)
    fig = go.Figure()
    if target == "line":
        li = st.session_state.zoom_line if st.session_state.zoom_line is not None else int(top.iloc[0]["line"])
        r = lines.iloc[li]
        daily = pd.Series(load[:, li], index=times).resample("D").max()
        no_ai = pd.Series(no_ai_flows()[:, li], index=times).resample("D").max()
        fig.add_scatter(x=no_ai.index, y=no_ai, name="without AI", line=dict(color=BEFORE, width=1))
        fig.add_scatter(x=daily.index, y=daily, name="with AI fleet", line=dict(color=STRESS, width=2))
        fig.add_hline(y=100, line_dash="dot", line_color="#DC2626", annotation_text="rating")
        fig.update_layout(title=f"{r['from']} – {r['to']}: daily max loading", yaxis_title="% of rating")
    else:
        unsched = preset_sites(st.session_state.fleet, "unscheduled", gr) if st.session_state.fleet != "custom" \
            else unscheduled_sites(custom, gr)
        day = times[hr].normalize()
        win = slice(day - pd.Timedelta(days=3), day + pd.Timedelta(days=4))
        fig.add_scatter(x=unsched.reindex(times)[target].loc[win].index, y=unsched.reindex(times)[target].loc[win],
                        name="unscheduled", line=dict(color=BEFORE, dash="dot"))
        fig.add_scatter(x=sites_a[target].loc[win].index, y=sites_a[target].loc[win],
                        name=i18n.strategy(st.session_state.strategy), line=dict(color=AFTER, width=2))
        fig.update_layout(title=f"{target}: MW around the selected hour", yaxis_title="MW")
    fig.add_vline(x=times[hr], line_color="#64748B", line_dash="dash")
    chart(fig, 330)

# ---------------------------------------------------------------- results summary download
summary_rows = []
for f in FLEETS:
    for s in STRATEGIES:
        sm = preset_sites(f, s, gr)
        if sm is None:
            continue
        sm_sum = fleet_flows(sm.reindex(times).ffill())[2]
        cost, co2 = fleet_cost_co2(f, s)
        summary_rows.append({"fleet": f, "strategy": s, "overload_hours": sm_sum["overload_hours"],
                             "overload_mwh": round(sm_sum["overload_mwh"], 1),
                             "max_loading_pct": round(sm_sum["max_loading"], 1), "cost_chg_pct": cost,
                             "co2_marginal_chg_pct": co2})
if summary_rows:
    download(pd.DataFrame(summary_rows), "grid_explorer_summary.csv", t("summary"))

if st.session_state.playing:
    time.sleep(0.6)
    st.rerun()
