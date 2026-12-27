"""Full-year DC power flow on the OSM-based Turkish 380 kV network (build_tr_network.py):
where does an AI data-centre fleet congest the grid, and does scheduling relieve it?

Each hour of 2025:
  - generation by fuel = EPIAS real-time generation, split over that fuel's mapped plants by capacity;
  - demand = total licensed generation (so the hour balances), split over buses by load weight;
  - the AI fleet is extra demand at its sites, met by the plants that follow demand in 2025
    (dam hydro and gas, in the 63/37 ratio found in marginal_carbon.py's dispatch check).
Flows come from a PTDF matrix (DC power flow), line limit = sqrt(3) x 380 kV x 2.58 kA x circuits.

Siting:
  screen     1 GW at each candidate site, one at a time (where can the grid host AI?)
  scenarios  5 GW fleet, "west" (Istanbul 50% / Ankara 25% / Izmir 25%) vs "east-hydro" siting,
             each unscheduled / price-taker / fleet-aware scheduled

Outputs: data/processed/{model}_grid_case.csv, {model}_site_screen.csv, figures/{model}_grid_map.png
Usage:   python tr_grid_case.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
from scipy.spatial import cKDTree

from build_tr_network import xy
from dc_load_model import DCConfig
from scheduler import load_inputs, schedule

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
FIG = ROOT / "figures"
WEIGHTS = (0.4, 0.3, 0.3)
# Planning limit: lines may be loaded up to LIMIT_PU of their thermal rating (security margin, a simple
# stand-in for N-1). A line is "overloaded" above this limit.
LIMIT_PU = 0.9


def line_limits(rating, base_flows):
    """Planning limit per line (MW) and the calibration mask.

    limit = LIMIT_PU x thermal rating. The real 2025 grid carried 2025 demand within its limits, so a
    line the model already loads above its limit without any AI fleet (missing parallel circuits or
    lines built after the dataset) gets a limit of 1.05 x its highest 2025 flow instead."""
    limit = LIMIT_PU * np.asarray(rating, dtype=float)
    peak = np.abs(base_flows).max(axis=0)
    calib = peak * 1.05 > limit
    return np.where(calib, peak * 1.05, limit), calib


SITES = {  # candidate AI data-centre locations (lat, lon)
    "Istanbul (Gebze)": (40.80, 29.43), "Ankara": (39.93, 32.86), "Izmir": (38.42, 27.14),
    "Bursa": (40.19, 29.06), "Adana": (37.00, 35.32), "Elazig (Keban hydro)": (38.67, 39.22),
    "Erzurum": (39.90, 41.27), "Konya (solar)": (37.87, 32.48),
    "Diyarbakir": (37.914, 40.231), "Batman": (37.881, 41.135),
}
# every Bilkent grid node can also be used as a site, by its node name (e.g. "ELAZIG_Keban")
if (OUT / "bilkent_buses.csv").exists():
    for _n, _la, _lo in pd.read_csv(OUT / "bilkent_buses.csv")[["name", "lat", "lon"]].itertuples(index=False):
        SITES.setdefault(_n, (_la, _lo))
FLEETS = {"west": {"Istanbul (Gebze)": 0.5, "Ankara": 0.25, "Izmir": 0.25},
          "east-hydro": {"Elazig (Keban hydro)": 0.5, "Erzurum": 0.25, "Konya (solar)": 0.25}}
FUEL_COLS = {"hydro": ["dammedHydro", "river"], "gas": ["naturalGas", "lng"],
             "coal": ["lignite", "importCoal", "blackCoal", "asphaltiteCoal"], "wind": ["wind"], "solar": ["sun"],
             "geothermal": ["geothermal"], "bio": ["biomass", "wasteheat"], "oil": ["fueloil", "naphta"]}
FOLLOW = {"hydro": 0.63, "gas": 0.37}  # who meets extra demand (marginal_carbon.py dispatch check)


def ptdf(net):
    """Line x bus PTDF in MW per MW, slack bus as reference."""
    nb = len(net.bus)
    pos = {b: i for i, b in enumerate(net.bus.index)}
    f = net.line["from_bus"].map(pos).to_numpy()
    t = net.line["to_bus"].map(pos).to_numpy()
    x = net.line["x_ohm_per_km"] * net.line["length_km"] / net.line["parallel"] / (380 ** 2 / 100)  # pu, 100 MVA
    b = 1 / x.to_numpy()
    nl = len(f)
    A = np.zeros((nl, nb))
    A[np.arange(nl), f] = 1
    A[np.arange(nl), t] = -1
    Bbus = A.T @ (b[:, None] * A)
    slack = pos[net.ext_grid.bus.iloc[0]]
    keep = [i for i in range(nb) if i != slack]
    inv = np.zeros((nb, nb))
    inv[np.ix_(keep, keep)] = np.linalg.inv(Bbus[np.ix_(keep, keep)])
    return (b[:, None] * A) @ inv, pos  # flows (pu) per injection (pu); scale-free


def site_bus(buses, latlon):
    tree = cKDTree(xy(buses["lat"], buses["lon"]))
    _, i = tree.query(xy([latlon[0]], [latlon[1]]))
    return int(buses.iloc[i[0]]["bus"])


def injections(net, buses, plants, gen, pos):
    """Hourly bus injections (hours x buses, MW) without the AI fleet."""
    nb, T = len(net.bus), len(gen)
    P = np.zeros((T, nb))
    fuel_tot = pd.DataFrame({f: gen[[c for c in cols if c in gen]].apply(pd.to_numeric, errors="coerce")
                             .fillna(0).sum(axis=1) for f, cols in FUEL_COLS.items()})
    for fuel, g in plants.groupby("fuel"):
        share = g.groupby("bus")["mw"].sum() / g["mw"].sum()
        for bus, s in share.items():
            P[:, pos[bus]] += fuel_tot[fuel].to_numpy() * s
    load_tot = P.sum(axis=1)
    w = buses.set_index("bus")["load_weight"]
    for bus, s in w.items():
        P[:, pos[bus]] -= load_tot * s
    follow = np.zeros(nb)  # where the fleet's extra energy comes from
    for fuel, frac in FOLLOW.items():
        g = plants[plants["fuel"] == fuel]
        for bus, s in (g.groupby("bus")["mw"].sum() / g["mw"].sum()).items():
            follow[pos[bus]] += frac * s
    return P, follow


def congestion(flows, limit, label):
    load = np.abs(flows) / limit
    worst = load.max(axis=1)
    over = np.clip(load - 1, 0, None) * limit  # MW above rating
    return {"case": label, "max_line_loading_pct": worst.max() * 100,
            "hours_any_line_over_100": int((worst > 1).sum()),
            "overload_mwh": over.sum(),
            "hours_any_line_over_90": int((worst > 0.9).sum()),
            "lines_ever_over_100": int((load > 1).any(axis=0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet-gw", type=float, default=5.0)
    ap.add_argument("--screen-gw", type=float, default=1.0)
    ap.add_argument("--foresight", choices=["perfect", "forecast"], default="forecast")
    ap.add_argument("--penalty", type=float, default=20.0, help="overload penalty in the location-aware LP")
    ap.add_argument("--model", choices=["osm", "bilkent"], default="bilkent",
                    help="osm = build_tr_network.py (OSM 380 kV); bilkent = build_bilkent_network.py (116-node)")
    args = ap.parse_args()

    prefix = {"osm": "tr", "bilkent": "bilkent"}[args.model]
    net = pp.from_json(OUT / f"{prefix}_network.json")
    buses, plants = pd.read_csv(OUT / f"{prefix}_buses.csv"), pd.read_csv(OUT / f"{prefix}_plants.csv")
    plants = plants[plants["bus"].isin(net.bus.index)]
    H, pos = ptdf(net)
    vn = net.bus.loc[net.line["from_bus"], "vn_kv"].to_numpy()
    limit = np.sqrt(3) * vn * net.line["max_i_ka"].to_numpy() * net.line["parallel"].to_numpy()
    print(f"Model: {net.name}")

    df = load_inputs("base")
    gen = pd.read_csv(sorted(RAW.glob("rt-gen_*.csv"))[-1])
    gen.index = pd.to_datetime(gen["date"], utc=True).dt.tz_convert("Europe/Istanbul")
    gen = gen.reindex(df.index)
    P0, follow = injections(net, buses, plants, gen, pos)

    # Planning limit (LIMIT_PU x rating) with base-case calibration, see line_limits()
    rating = limit
    limit, calib = line_limits(rating, P0 @ H.T)
    print(f"Line limit {LIMIT_PU:.0%} of rating; calibrated {calib.sum()} of {len(limit)} lines: " + ", ".join(
        f"{net.bus.name[net.line.from_bus.iloc[i]]}-{net.bus.name[net.line.to_bus.iloc[i]]} "
        f"{LIMIT_PU * rating[i]:.0f}->{limit[i]:.0f} MW" for i in np.where(calib)[0]))

    def run(fleet_mw, sites):
        P = P0.copy()
        tot = np.asarray(fleet_mw)
        for site, frac in sites.items():
            P[:, pos[site_bus(buses, SITES[site])]] -= tot * frac
        P += tot[:, None] * follow[None, :]
        return P @ H.T

    base_rows = [congestion(P0 @ H.T, limit, "no AI fleet")]

    # site screen: 1 GW unscheduled at each candidate
    cfg = DCConfig()
    unit = df["facility_mw"].to_numpy() / df["facility_mw"].max()  # per-unit shape
    screen = []
    for site in SITES:
        r = congestion(run(unit * args.screen_gw * 1000, {site: 1.0}), limit, site)
        r["bus"] = net.bus.loc[site_bus(buses, SITES[site]), "name"]
        screen.append(r)
        print(f"  screen {site}: {r['hours_any_line_over_100']} overloaded hours")
    screen = pd.DataFrame(screen)
    screen.to_csv(OUT / f"{args.model}_site_screen.csv", index=False)

    # 5 GW fleet scenarios
    k = args.fleet_gw * 1000 / cfg.capacity_mw
    cap = df["facility_mw"].max()
    sched = {"unscheduled": df["facility_mw"],
             "price-taker": schedule(df, cfg, WEIGHTS, "mef", args.foresight, False, cap)["sched_facility_mw"],
             "fleet-aware": schedule(df, cfg, WEIGHTS, "mef", args.foresight, False, cap,
                                     fleet_k=k, peak_weight=50.0)["sched_facility_mw"]}
    base_flows = pd.DataFrame(P0 @ H.T, index=df.index)
    rows = list(base_rows)
    for fleet_name, sites in FLEETS.items():
        # location-aware: the TSO shares day-ahead line flows and each line's sensitivity to the fleet
        coef = follow @ H.T - sum(frac * H[:, pos[site_bus(buses, SITES[s])]] for s, frac in sites.items())
        grid = {"base": base_flows, "coef": coef, "limit": limit, "k": k, "penalty": args.penalty}
        loc = schedule(df, cfg, WEIGHTS, "mef", args.foresight, False, cap, fleet_k=k, peak_weight=50.0,
                       grid=grid)["sched_facility_mw"]
        for s_name, p in {**sched, "location-aware": loc}.items():
            r = congestion(run(p.to_numpy() * k, sites), limit, f"{args.fleet_gw:g} GW {fleet_name}, {s_name}")
            u = df["facility_mw"]
            r["cost_chg_pct"] = ((p * df["ptf"]).sum() / (u * df["ptf"]).sum() - 1) * 100
            r["co2_marginal_chg_pct"] = ((p * df["mef"]).sum() / (u * df["mef"]).sum() - 1) * 100
            r["system_peak_add_mw"] = (df["load_mwh"] + p * k).max() - df["load_mwh"].max()
            rows.append(r)
            print(f"  {r['case']}: {r['hours_any_line_over_100']} overloaded hours")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{args.model}_grid_case.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nSite screen (1 GW, unscheduled):")
    print(screen.round(1).to_string(index=False))
    print("\nFleet scenarios:")
    print(t.round(1).to_string(index=False))

    try:
        import matplotlib.pyplot as plt
        fl = run(sched["unscheduled"].to_numpy() * k, FLEETS["west"])
        load = (np.abs(fl) / limit).max(axis=0)
        fig, ax = plt.subplots(figsize=(11, 5))
        geo = buses.set_index("bus")
        for li, (fb, tb) in enumerate(zip(net.line["from_bus"], net.line["to_bus"])):
            c = "red" if load[li] > 1 else ("orange" if load[li] > 0.9 else "lightgrey")
            ax.plot([geo.loc[fb, "lon"], geo.loc[tb, "lon"]], [geo.loc[fb, "lat"], geo.loc[tb, "lat"]],
                    color=c, lw=2 if load[li] > 0.9 else 0.8)
        for site, (la, lo) in SITES.items():
            ax.scatter(lo, la, marker="*", s=120, color="tab:blue")
            ax.annotate(site, (lo, la), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"{net.name} - lines over 90% (orange) / 100% (red) in any hour,\n"
                     f"{args.fleet_gw:g} GW AI fleet in the west, unscheduled")
        ax.set_aspect(1 / np.cos(np.radians(39)))
        plt.tight_layout()
        plt.savefig(FIG / f"{args.model}_grid_map.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
