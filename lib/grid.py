"""Grid engine for the app: Bilkent 116-node Turkish 400 kV model, DC power flow via PTDF.

Everything heavy (network, PTDF, 8,760 hours of base flows, calibrated ratings) is built once
with st.cache_resource. A fleet's flows for all hours are one matrix product:
    flows = base_flows + site_MW (hours x sites) @ sensitivity (sites x lines)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from lib.data import PROC, csv, sites_file, weather_nodes

GEO_CASES = {  # strategy key -> case label in bilkent_<fleet>_geo_shift.csv
    "unscheduled": "unscheduled",
    "location-aware": "location-aware, time shifting only",
    "moving-work": "+ move batch/training between sites",
    "request-routing": "+ also route user requests between sites",
}


@dataclass
class Grid:
    net: object
    buses: pd.DataFrame        # bus, name, lat, lon, load_weight
    plants: pd.DataFrame
    df: pd.DataFrame           # hourly inputs incl. data-centre load model (load_inputs)
    H: np.ndarray              # lines x buses PTDF
    pos: dict
    limit: np.ndarray          # calibrated line ratings, MW
    base: np.ndarray           # hours x lines flows without AI
    follow: np.ndarray         # where the extra energy comes from (bus weights)
    lines: pd.DataFrame        # line table with names and coordinates

    def sensitivity(self, bus: int) -> np.ndarray:
        return self.follow @ self.H.T - self.H[:, self.pos[bus]]

    def bus_of(self, name: str) -> int:
        """Grid bus for a preset site name or a node name."""
        import tr_grid_case as g
        if name in g.SITES:
            return g.site_bus(self.buses, g.SITES[name])
        return int(self.buses.loc[self.buses["name"] == name, "bus"].iloc[0])

    def latlon(self, name: str):
        b = self.buses.set_index("bus").loc[self.bus_of(name)]
        return float(b["lat"]), float(b["lon"])


@st.cache_resource(show_spinner="Building the Turkish grid model (once)...")
def grid() -> Grid | None:
    import pandapower as pp
    import tr_grid_case as g
    from scheduler import load_inputs

    if not (PROC / "bilkent_network.json").exists():
        return None
    net = pp.from_json(PROC / "bilkent_network.json")
    buses = pd.read_csv(PROC / "bilkent_buses.csv")
    plants = pd.read_csv(PROC / "bilkent_plants.csv")
    plants = plants[plants["bus"].isin(net.bus.index)]
    df = load_inputs("base")
    H, pos = g.ptdf(net)
    vn = net.bus.loc[net.line["from_bus"], "vn_kv"].to_numpy()
    rating = np.sqrt(3) * vn * net.line["max_i_ka"].to_numpy() * net.line["parallel"].to_numpy()
    gen = pd.read_csv(sorted(g.RAW.glob("rt-gen_*.csv"))[-1])
    gen.index = pd.to_datetime(gen["date"], utc=True).dt.tz_convert("Europe/Istanbul")
    P0, follow = g.injections(net, buses, plants, gen.reindex(df.index), pos)
    base = P0 @ H.T
    limit, calibrated = g.line_limits(rating, base)  # planning limit (LIMIT_PU x rating) + calibration

    geo = buses.set_index("bus")
    lines = pd.DataFrame({
        "line": range(len(net.line)),
        "from": net.bus.name[net.line["from_bus"]].to_numpy(),
        "to": net.bus.name[net.line["to_bus"]].to_numpy(),
        "from_lat": geo.loc[net.line["from_bus"], "lat"].to_numpy(),
        "from_lon": geo.loc[net.line["from_bus"], "lon"].to_numpy(),
        "to_lat": geo.loc[net.line["to_bus"], "lat"].to_numpy(),
        "to_lon": geo.loc[net.line["to_bus"], "lon"].to_numpy(),
        "rating_mw": limit, "original_rating_mw": rating, "calibrated": calibrated,
        "length_km": net.line["length_km"].to_numpy(),
    })
    return Grid(net, buses, plants, df, H, pos, limit, base, follow, lines)


def local_pue(name: str, gr: Grid) -> np.ndarray:
    """Hourly PUE from the node's (or preset site's) own 2025 weather."""
    from dc_load_model import DCConfig
    cfg = DCConfig()
    w = weather_nodes()
    col = f"site:{name}" if w is not None and f"site:{name}" in w else name
    if w is None or col not in w:
        return gr.df["pue"].to_numpy()
    temp = w[col].reindex(gr.df.index).interpolate(limit_direction="both").to_numpy()
    return cfg.pue_base + cfg.pue_per_degc * np.clip(temp - 15, 0, None)


def unscheduled_sites(sites: dict, gr: Grid) -> pd.DataFrame:
    """Hourly MW per site for an unscheduled fleet {site/node: GW}."""
    it = gr.df["it_mw"].to_numpy()  # 100 MW reference data centre
    return pd.DataFrame({s: it * local_pue(s, gr) * gw * 10 for s, gw in sites.items()}, index=gr.df.index)


@st.cache_data(show_spinner="Computing flows for all 8,760 hours...")
def fleet_flows(site_mw: pd.DataFrame, _gr_key: str = "bilkent"):
    """Flows (hours x lines) and per-line yearly statistics for a fleet's hourly site MW."""
    gr = grid()
    S = np.column_stack([gr.sensitivity(gr.bus_of(s)) for s in site_mw.columns])  # lines x sites
    flows = gr.base + site_mw.to_numpy() @ S.T
    load = np.abs(flows) / gr.limit * 100
    stats = gr.lines.copy()
    stats["max_loading_pct"] = load.max(axis=0)
    stats["hours_over_90"] = (load > 90).sum(axis=0)
    stats["hours_over_100"] = (load > 100).sum(axis=0)
    stats["overload_mwh"] = np.clip(np.abs(flows) - gr.limit, 0, None).sum(axis=0)
    worst = load.max(axis=1)
    summary = {"overload_hours": int((worst > 100).sum()),
               "overload_mwh": float(np.clip(np.abs(flows) - gr.limit, 0, None).sum()),
               "max_loading": float(load.max()), "hours_over_90": int((worst > 90).sum()),
               "worst_hour": int(worst.argmax())}
    return load, stats, summary


@st.cache_data(show_spinner=False)
def no_ai_flows():
    gr = grid()
    load = np.abs(gr.base) / gr.limit * 100
    return load


def preset_sites(fleet: str, strategy: str, gr: Grid) -> pd.DataFrame | None:
    import geo_scheduler as G
    if strategy == "unscheduled":
        df = sites_file(fleet, "unscheduled")
        return df if df is not None else unscheduled_sites(G.FLEETS[fleet], gr)
    return sites_file(fleet, strategy)


@st.cache_data(show_spinner="Scheduling the custom fleet for one week (LP)...")
def custom_scheduled(sites: tuple, strategy: str, start: str) -> pd.DataFrame:
    """Run geo_scheduler on a one-week window for a custom fleet {node: GW}."""
    import geo_scheduler as G
    import tr_grid_case as g
    from dc_load_model import DCConfig
    gr = grid()
    fleet = dict(sites)
    for name in fleet:  # make node names usable as sites
        if name not in g.SITES:
            g.SITES[name] = gr.latlon(name)
    G.FLEET.clear()
    G.FLEET.update(fleet)
    # custom nodes have weather under their node name, not "site:<name>": give the scheduler local PUE directly
    pue = pd.DataFrame({s: local_pue(s, gr) for s in fleet}, index=gr.df.index)
    original = G.site_pue
    G.site_pue = lambda df, cfg: pue.reindex(df.index)
    week = gr.df.loc[pd.Timestamp(start, tz="Europe/Istanbul"):].iloc[:168]
    geo, route = {"location-aware": (False, False), "moving-work": (True, False),
                  "request-routing": (True, True)}[strategy]
    try:
        mw, _, _ = G.run(week, DCConfig(), gr.net, gr.buses, gr.plants, "bilkent", geo, 0.5, "forecast", route=route)
    finally:
        G.site_pue = original
    return mw


def fleet_cost_co2(fleet: str, strategy: str):
    t = csv(f"bilkent_{fleet}_geo_shift.csv")
    if t is None:
        return None, None
    row = t[t["case"] == GEO_CASES[strategy]]
    if row.empty:
        return None, None
    return float(row["cost_chg_pct"].iloc[0]), float(row["co2_marginal_chg_pct"].iloc[0])


def battery_for(fleet: str):
    b = csv("battery_sizing.csv")
    if b is None:
        return None
    r = b[(b["model"] == "bilkent") & (b["fleet"] == fleet) & (b["site"] == "TOTAL")]
    return None if r.empty else (float(r["battery_mw"].iloc[0]), float(r["battery_mwh"].iloc[0]))
