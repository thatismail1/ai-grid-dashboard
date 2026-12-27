"""Build an open-data model of the Turkish 380 kV transmission backbone from OpenStreetMap.

Method (same family as GridKit / PyPSA-Eur):
  1. Buses: end points of every 380/400 kV OSM line, clustered within SNAP_KM, so lines that
     meet at a substation or junction share a bus. Each bus is named after the nearest OSM
     substation. Only the largest connected island is kept. Chains of degree-2 junctions are
     merged into single lines.
  2. Lines: standard 380 kV type used by PyPSA-Eur ("Al/St 240/40 4-bundle 380.0":
     r 0.03 ohm/km, x 0.246 ohm/km, c 13.2 nF/km, 2.58 kA per circuit). Circuits from the OSM
     `circuits` tag, else cables/3, else 1. Length = geometric length x 1.0 (OSM geometry).
  3. Generators: OSM power plants with a capacity tag, attached to the nearest bus, grouped by
     fuel. Each hour the fuel's total output (EPIAS real-time generation) is split across that
     fuel's plants by capacity. Nuclear excluded (Akkuyu not generating in 2025).
  4. Demand: national consumption net of unlicensed solar, split across buses by the number of
     154 kV substations nearest to each bus (proxy for where demand is served).

Output: data/processed/tr_network.json (pandapower), tr_buses.csv, tr_plants.csv, tr_network_summary.txt
Usage:  python build_tr_network.py
"""
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
from scipy.spatial import cKDTree

ROOT = Path(__file__).parent
OSM = ROOT / "data" / "raw" / "osm_tr"
OUT = ROOT / "data" / "processed"
SNAP_KM = 1.5
LINE = {"r_ohm_per_km": 0.03, "x_ohm_per_km": 0.246, "c_nf_per_km": 13.2, "max_i_ka": 2.58}
FUEL = {  # OSM plant:source -> EPIAS fuel group
    "hydro": "hydro", "gas": "gas", "coal": "coal", "lignite": "coal", "wind": "wind", "solar": "solar",
    "geothermal": "geothermal", "asphaltite": "coal", "gas;waste_heat": "gas", "oil": "oil",
    "biogas": "bio", "biomass": "bio", "waste": "bio",
}


def km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = 0.5 - math.cos((lat2 - lat1) * p) / 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * (1 - math.cos((lon2 - lon1) * p)) / 2
    return 12742 * math.asin(math.sqrt(a))


def xy(lat, lon):
    """Equirectangular projection in km (good enough for clustering inside Turkey)."""
    return np.column_stack([np.asarray(lon) * 111.32 * math.cos(math.radians(39)), np.asarray(lat) * 110.57])


def parse_mw(s):
    m = re.match(r"\s*([\d.]+)\s*(GW|MW|kW|W)?", (s or "").replace(",", "."))
    if not m:
        return None
    return float(m.group(1)) * {"GW": 1000, "kW": 1e-3, "W": 1e-6}.get(m.group(2), 1)


def circuits(tags):
    if tags.get("circuits", "").isdigit():
        return int(tags["circuits"])
    if tags.get("cables", "").isdigit():
        return max(1, int(tags["cables"]) // 3)
    return 1


def build():
    lines = json.loads((OSM / "lines_380.json").read_text(encoding="utf-8"))["elements"]
    subs = json.loads((OSM / "substations.json").read_text(encoding="utf-8"))["elements"]
    plants = json.loads((OSM / "plants.json").read_text(encoding="utf-8"))["elements"]

    # 1. line segments and their end points
    segs = []
    for e in lines:
        g = e.get("geometry") or []
        if len(g) < 2:
            continue
        length = sum(km(a["lat"], a["lon"], b["lat"], b["lon"]) for a, b in zip(g, g[1:]))
        segs.append({"a": (g[0]["lat"], g[0]["lon"]), "b": (g[-1]["lat"], g[-1]["lon"]),
                     "km": length, "circ": circuits(e["tags"]), "name": e["tags"].get("name", "")})
    ends = np.array([s["a"] for s in segs] + [s["b"] for s in segs])
    tree = cKDTree(xy(ends[:, 0], ends[:, 1]))
    # union-find clustering of end points within SNAP_KM
    parent = list(range(len(ends)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in tree.query_pairs(SNAP_KM):
        parent[find(i)] = find(j)
    cluster = np.array([find(i) for i in range(len(ends))])
    ids = {c: n for n, c in enumerate(np.unique(cluster))}
    bus_of = np.array([ids[c] for c in cluster])
    nb = len(ids)
    bus_ll = np.zeros((nb, 2))
    for k in range(nb):
        bus_ll[k] = ends[bus_of == k].mean(axis=0)
    n = len(segs)
    edges = [(bus_of[i], bus_of[n + i], segs[i]) for i in range(n) if bus_of[i] != bus_of[n + i]]

    # largest connected component
    adj = defaultdict(set)
    for a, b, _ in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen, comps = set(), []
    for s in adj:
        if s in seen:
            continue
        stack, comp = [s], set()
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            stack.extend(adj[u] - comp)
        seen |= comp
        comps.append(comp)
    main = max(comps, key=len)
    edges = [e for e in edges if e[0] in main]

    # merge parallel ways between the same buses: keep electrical sum (circuits add)
    # and collapse degree-2 junctions that have no substation nearby
    sub_pts = []
    for s in subs:
        c = s.get("center") or ({"lat": s["lat"], "lon": s["lon"]} if "lat" in s else None)
        if c:
            sub_pts.append((c["lat"], c["lon"], s.get("tags", {}).get("name", ""), s.get("tags", {}).get("voltage", "")))
    sub_ll = np.array([(a, b) for a, b, _, _ in sub_pts])
    sub_tree = cKDTree(xy(sub_ll[:, 0], sub_ll[:, 1]))
    d_sub, i_sub = sub_tree.query(xy(bus_ll[:, 0], bus_ll[:, 1]))
    is_station = d_sub < 2.0

    def key(a, b):
        return (a, b) if a < b else (b, a)
    lines_ab = defaultdict(list)
    for a, b, s in edges:
        lines_ab[key(a, b)].append(s)

    changed = True
    while changed:
        changed = False
        deg = defaultdict(set)
        for a, b in lines_ab:
            deg[a].add(b)
            deg[b].add(a)
        for v, nbrs in deg.items():
            if len(nbrs) == 2 and not is_station[v]:
                u, w = sorted(nbrs)
                l1, l2 = lines_ab.pop(key(u, v)), lines_ab.pop(key(v, w))
                # series: length adds; circuits = min of the two sections
                lines_ab[key(u, w)].append({"km": np.mean([s["km"] for s in l1]) + np.mean([s["km"] for s in l2]),
                                            "circ": min(sum(s["circ"] for s in l1), sum(s["circ"] for s in l2)),
                                            "name": l1[0]["name"]})
                changed = True
                break

    used = sorted({x for ab in lines_ab for x in ab})
    net = pp.create_empty_network(name="Turkey 380 kV (OSM)", f_hz=50)
    bidx = {}
    buses = []
    for v in used:
        name = sub_pts[i_sub[v]][2] if d_sub[v] < 5 else f"junction {v}"
        bidx[v] = pp.create_bus(net, vn_kv=380, name=name, geodata=(bus_ll[v, 1], bus_ll[v, 0]))
        buses.append({"bus": bidx[v], "name": name, "lat": bus_ll[v, 0], "lon": bus_ll[v, 1]})
    for (a, b), ss in lines_ab.items():
        length = max(np.mean([s["km"] for s in ss]), 0.5)
        circ = max(sum(s["circ"] for s in ss), 1)
        pp.create_line_from_parameters(net, bidx[a], bidx[b], length_km=length, parallel=circ,
                                       name=ss[0]["name"], **LINE)
    buses = pd.DataFrame(buses)
    btree = cKDTree(xy(buses["lat"], buses["lon"]))

    # 3. power plants
    prow = []
    for p in plants:
        t = p.get("tags", {})
        fuel = FUEL.get(t.get("plant:source"))
        mw = parse_mw(t.get("plant:output:electricity"))
        c = p.get("center") or ({"lat": p.get("lat"), "lon": p.get("lon")} if "lat" in p else None)
        if not fuel or not mw or not c or mw < 1:
            continue
        _, i = btree.query(xy([c["lat"]], [c["lon"]]))
        prow.append({"name": t.get("name", ""), "fuel": fuel, "mw": mw, "lat": c["lat"], "lon": c["lon"],
                     "bus": int(buses.iloc[i[0]]["bus"])})
    plants_df = pd.DataFrame(prow)

    # 4. demand weights: 154 kV substations nearest to each bus
    s154 = np.array([(a, b) for a, b, _, v in sub_pts if "154000" in v or v.startswith("154")])
    _, nearest = btree.query(xy(s154[:, 0], s154[:, 1]))
    w = np.bincount(nearest, minlength=len(buses)).astype(float)
    buses["load_weight"] = (w + 0.05) / (w + 0.05).sum()  # small floor so every bus has some load

    # slack at the bus with most thermal capacity
    therm = plants_df[plants_df["fuel"].isin(["coal", "gas"])].groupby("bus")["mw"].sum()
    pp.create_ext_grid(net, bus=int(therm.idxmax()), vm_pu=1.0, name="slack")
    return net, buses, plants_df


def main():
    net, buses, plants = build()
    OUT.mkdir(parents=True, exist_ok=True)
    pp.to_json(net, OUT / "tr_network.json")
    buses.to_csv(OUT / "tr_buses.csv", index=False)
    plants.to_csv(OUT / "tr_plants.csv", index=False)
    circuit_km = (net.line["length_km"] * net.line["parallel"]).sum()
    lines = [
        f"Buses: {len(net.bus)}, lines: {len(net.line)}",
        f"Route length: {net.line['length_km'].sum():,.0f} km, circuit length: {circuit_km:,.0f} km "
        f"(TEIAS reports roughly 20-25 thousand km of 380 kV circuits; compare in the paper)",
        "Plants mapped (MW by fuel): " + ", ".join(f"{k} {v:,.0f}" for k, v in
                                               plants.groupby("fuel")["mw"].sum().sort_values(ascending=False).items()),
        f"Slack bus: {net.bus.loc[net.ext_grid.bus.iloc[0], 'name']}",
    ]
    (OUT / "tr_network_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
