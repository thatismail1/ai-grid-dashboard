"""Geographic shifting: a multi-site AI fleet moves batch and training work between its data
centres to avoid local grid congestion, on top of time shifting.

Fleets (5 GW): mixed       west 3 GW (Istanbul 1.5, Ankara 0.75, Izmir 0.75), east 2 GW (Elazig 1, Erzurum/Konya 0.5)
               west-heavy  west 4 GW (Istanbul 2, Ankara 1, Izmir 1), east 1 GW (Elazig 0.5, Erzurum/Konya 0.25)
               hosting-based  sites picked from the hosting-capacity map: Diyarbakir 1.2, Elazig 1.2,
                              Batman 0.8, Erzurum 0.8, Konya 0.6, Ankara 0.4 GW
Every site has the 100 MW data centre's IT workload shape (dc_load_model.py), scaled to its size, with
its own cooling efficiency (PUE) from its own 2025 weather (fetch_weather_nodes.py).

Per site s, class c, hour t, utilisation u[s,c,t]:
  batch      0 <= u <= 1          work pooled across sites, conserved per day   (can move anywhere)
  training   m*base <= u <= 1     work pooled across sites, conserved per week  (share m must stay
                                  local: big runs are tied to their cluster; default m = 0.5)
  reasoning  (1-cut)*base <= u <= base, local (latency)        interactive: fixed, local
  with request routing (third case): interactive and reasoning requests can be served by any site
  (Turkey-wide network latency ~15-25 ms); hourly totals are kept, reasoning may still be shortened
  without --geo, work is conserved per site instead (time shifting only, = location-aware scheduler)
Constraints: site capacity; all line flows within rating (soft, overload slack, TSO forecast);
Objective: fleet MW x (cost / marginal-carbon / demand signal) + quality penalty + overload penalty.
Rolling day-ahead: day D uses actual PTF, EPIAS load forecast and actual base flows (TSO forecast);
later days of the week use same-hour-last-week values. Day D is committed, then the window rolls.

Outputs: data/processed/{model}_{fleet}_geo_shift.csv, figures/{model}_{fleet}_geo_shift.png
Usage:   python geo_scheduler.py --model bilkent --fleet west-heavy
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import tr_grid_case as g
from dc_load_model import DCConfig
from scheduler import FLEX, Scaler, class_mw_per_util, load_inputs, make_signal, naive

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
FIG = ROOT / "figures"
WEIGHTS = (0.4, 0.3, 0.3)
FLEETS = {  # GW per site
    "mixed": {"Istanbul (Gebze)": 1.5, "Ankara": 0.75, "Izmir": 0.75,
              "Elazig (Keban hydro)": 1.0, "Erzurum": 0.5, "Konya (solar)": 0.5},
    # grid-aware siting: chosen jointly by site_selection.py at the planning limit (falls back to the
    # first, hand-picked version when that file is missing)
    "hosting-based": {"Diyarbakir": 1.2, "Elazig (Keban hydro)": 1.2, "Batman": 0.8, "Erzurum": 0.8,
                      "Konya (solar)": 0.6, "Ankara": 0.4},
    "west-heavy": {"Istanbul (Gebze)": 2.0, "Ankara": 1.0, "Izmir": 1.0,
                   "Elazig (Keban hydro)": 0.5, "Erzurum": 0.25, "Konya (solar)": 0.25},
}
_SEL = Path(__file__).parent / "data" / "processed" / "site_selection.json"
if _SEL.exists():
    FLEETS["hosting-based"] = json.loads(_SEL.read_text(encoding="utf-8"))["fleet"]
_OPT = Path(__file__).parent / "data" / "processed" / "milp_vs_greedy.json"
if _OPT.exists():  # optimal siting: the MILP solution of the same siting problem (milp_siting.py)
    FLEETS["optimal"] = json.loads(_OPT.read_text(encoding="utf-8"))["milp"]["fleet_gw"]
_N1 = Path(__file__).parent / "data" / "processed" / "n1_milp.json"
if _N1.exists():  # N-1-aware optimal siting (ai-grid-milp/n1_milp.py)
    FLEETS["optimal-n1"] = json.loads(_N1.read_text(encoding="utf-8"))["fleet_gw"]
_ROB = Path(__file__).parent / "data" / "processed" / "robust_fleet.json"
if _ROB.exists():  # supply-robust siting (ai-grid-milp/robust_fleet.py)
    FLEETS["robust"] = json.loads(_ROB.read_text(encoding="utf-8"))["fleet_gw"]
FLEET = dict(FLEETS["mixed"])
# N-1-aware scheduling: (monitored line, outage) pairs to keep within limits, from ai-grid-milp/n1_pairs.py.
# Empty = normal-state limits only (the original scheduler).
N1_PAIRS = []
N1_MARGIN = 0.95


def lodf_matrix(net, H, pos):
    f = net.line["from_bus"].map(pos).to_numpy()
    t = net.line["to_bus"].map(pos).to_numpy()
    phi = H[:, f] - H[:, t]
    denom = 1 - np.diag(phi)
    radial = np.abs(denom) < 1e-6
    Lm = phi / np.where(radial, np.nan, denom)[None, :]
    Lm[:, radial] = 0.0
    return Lm


class LP:
    """Tiny helper to assemble a sparse LP."""
    def __init__(self):
        self.n, self.c, self.lb, self.ub = 0, [], [], []
        self.ub_rows, self.eq_rows = [], []  # (cols, vals, rhs)

    def var(self, size, cost, lo, hi):
        i = self.n
        self.n += size
        self.c += list(np.broadcast_to(cost, size))
        self.lb += list(np.broadcast_to(lo, size))
        self.ub += list(np.broadcast_to(hi, size))
        return np.arange(i, i + size)

    def le(self, cols, vals, rhs):
        self.ub_rows.append((np.asarray(cols), np.asarray(vals, float), rhs))

    def eq(self, cols, vals, rhs):
        self.eq_rows.append((np.asarray(cols), np.asarray(vals, float), rhs))

    @staticmethod
    def _mat(rows, n):
        r = np.concatenate([np.full(len(c), i) for i, (c, _, _) in enumerate(rows)])
        c = np.concatenate([c for c, _, _ in rows])
        v = np.concatenate([v for _, v, _ in rows])
        return coo_matrix((v, (r, c)), shape=(len(rows), n)).tocsr(), np.array([b for _, _, b in rows])

    def solve(self):
        A, b = self._mat(self.ub_rows, self.n)
        E, e = self._mat(self.eq_rows, self.n) if self.eq_rows else (None, None)
        res = linprog(self.c, A_ub=A, b_ub=b, A_eq=E, b_eq=e,
                      bounds=list(zip(self.lb, [None if np.isinf(x) else x for x in self.ub])), method="highs")
        if not res.success:
            raise RuntimeError(res.message)
        return res.x


def site_pue(df, cfg):
    """Each candidate site's hourly PUE from its own 2025 weather (fetch_weather_nodes.py);
    falls back to the load model's PUE when the file is missing."""
    files = sorted(g.RAW.glob("weather_nodes_*.csv"))
    out = pd.DataFrame(index=df.index)
    if not files:
        for s in g.SITES:
            out[s] = df["pue"]
        return out
    w = pd.read_csv(files[-1])
    w.index = pd.to_datetime(w["date"], utc=True).dt.tz_convert("Europe/Istanbul")
    w = w.reindex(df.index).interpolate(limit_direction="both")
    for s in g.SITES:
        col = f"site:{s}" if f"site:{s}" in w else s  # preset sites, or grid nodes by node name
        if col in w:
            out[s] = cfg.pue_base + cfg.pue_per_degc * np.clip(w[col] - 15, 0, None)
        else:
            out[s] = df["pue"]
    return out


def solve_window(w, cfg, kmw, ks, coefs, base_fl, limit, signal, pools, geo, opts):
    """One LP over the hours in w for all sites. Returns {site: {class: util array}}."""
    T, S = len(w), len(ks)
    lim = np.broadcast_to(limit, (T, np.shape(limit)[-1]))  # per-hour limits (N-1 caps vary by hour)
    route = opts["route"]
    CL = FLEX + (("interactive",) if route else ())
    pues = opts["pue"]  # S x T: each site's own PUE (local weather)
    base = {c: w[f"util_{c}"].to_numpy() for c in FLEX + ("interactive",)}
    slope = [{c: kmw[c][1] * pues[s] for c in CL} for s in range(S)]
    fixed = [sum(kmw[c][0] * pues[s] for c in FLEX + ("interactive",)) for s in range(S)]  # idle draw
    if not route:  # interactive load stays where it is: fixed
        fixed = [fixed[s] + kmw["interactive"][1] * pues[s] * base["interactive"] for s in range(S)]
    lp = LP()
    U = {}
    for s in range(S):
        k = ks[s]
        sl = slope[s]
        U[s, "batch"] = lp.var(T, k * sl["batch"] * signal, 0, 1)
        U[s, "training"] = lp.var(T, k * sl["training"] * signal, opts["train_local"] * base["training"], 1)
        if route:  # requests can be served by any site: per-site bounds 0..1, totals pooled per hour below
            U[s, "reasoning"] = lp.var(T, k * sl["reasoning"] * (signal - opts["q"]), 0, 1)
            U[s, "interactive"] = lp.var(T, k * sl["interactive"] * signal, 0, 1)
        else:
            U[s, "reasoning"] = lp.var(T, k * sl["reasoning"] * (signal - opts["q"]),
                                       (1 - cfg.reasoning_max_cut) * base["reasoning"], base["reasoning"])
        for t in range(T):  # site capacity (per 100 MW unit)
            lp.le([U[s, c][t] for c in CL], [sl[c][t] for c in CL], opts["cap"] - fixed[s][t])
    if route:  # every hour, all requests are served somewhere in the fleet
        K = ks.sum()
        for t in range(T):
            cols = [U[s, "interactive"][t] for s in range(S)]
            lp.eq(cols, ks, K * base["interactive"][t])
            cols = [U[s, "reasoning"][t] for s in range(S)]
            lp.le(cols, ks, K * base["reasoning"][t])
            lp.le(cols, -ks, -K * (1 - cfg.reasoning_max_cut) * base["reasoning"][t])

    # work conservation: batch per day, training per window (pooled across sites if geo)
    days = pd.Index(w.index.date)
    groups = [range(S)] if geo else [[s] for s in range(S)]
    for grp in groups:
        for d in days.unique():
            idx = np.where(days == d)[0]
            cols = np.concatenate([U[s, "batch"][idx] for s in grp])
            vals = np.concatenate([np.full(len(idx), ks[s]) for s in grp])
            lp.eq(cols, vals, sum(ks[s] * base["batch"][idx].sum() for s in grp))
        cols = np.concatenate([U[s, "training"] for s in grp])
        vals = np.concatenate([np.full(T, ks[s]) for s in grp])
        lp.eq(cols, vals, sum(pools["training"][s] for s in grp))

    # line flows: base + sum_s coef_s * k_s * P_s  within +-limit (soft)
    L = lim.shape[1]
    slack = lp.var(T * L, opts["penalty"], 0, np.inf).reshape(T, L)
    for t in range(T):
        const = base_fl[t] + sum(coefs[s] * ks[s] * fixed[s][t] for s in range(S))
        cols = [U[s, c][t] for s in range(S) for c in CL]
        for l in range(L):
            vals = [coefs[s][l] * ks[s] * slope[s][c][t] for s in range(S) for c in CL]
            lp.le(cols + [slack[t, l]], vals + [-1], lim[t, l] - const[l])
            lp.le(cols + [slack[t, l]], [-v for v in vals] + [-1], lim[t, l] + const[l])
    x = lp.solve()
    return {s: {c: x[U[s, c]] for c in CL} for s in range(S)}


def run(df, cfg, net, buses, plants, model, geo, train_local, foresight="forecast", penalty=20.0, route=False):
    H, pos = g.ptdf(net)
    vn = net.bus.loc[net.line["from_bus"], "vn_kv"].to_numpy()
    limit = np.sqrt(3) * vn * net.line["max_i_ka"].to_numpy() * net.line["parallel"].to_numpy()
    gen = pd.read_csv(sorted(g.RAW.glob("rt-gen_*.csv"))[-1])
    gen.index = pd.to_datetime(gen["date"], utc=True).dt.tz_convert("Europe/Istanbul")
    P0, follow = g.injections(net, buses, plants, gen.reindex(df.index), pos)
    base_all = P0 @ H.T
    limit, _ = g.line_limits(limit, base_all)  # LIMIT_PU x rating + base-case calibration

    sites = list(FLEET)
    ks = np.array([FLEET[s] * 1000 / cfg.capacity_mw for s in sites])  # 100 MW units per site
    coefs = [follow @ H.T - H[:, pos[g.site_bus(buses, g.SITES[s])]] for s in sites]
    reach = np.abs(base_all).max(0) + sum(np.abs(c) * k * cfg.capacity_mw for c, k in zip(coefs, ks))
    keep = reach > 0.9 * limit
    coefs_k = [c[keep] for c in coefs]
    n_norm = None
    base_sel = base_all[:, keep]
    lim_sel = limit[keep]
    if N1_PAIRS:  # each pair = a virtual line: post-contingency flow f_l + LODF[l,k] f_k
        Lm = lodf_matrix(net, H, pos)
        rating = np.sqrt(3) * vn * net.line["max_i_ka"].to_numpy() * net.line["parallel"].to_numpy()
        emerg = np.where(limit > g.LIMIT_PU * rating + 1e-6, limit / g.LIMIT_PU, rating)
        pl = np.array([p[0] for p in N1_PAIRS]); pk = np.array([p[1] for p in N1_PAIRS])
        lo = Lm[pl, pk]
        coefs_k_extra = [c[pl] + lo * c[pk] for c in coefs]
        base_p = base_all[:, pl] + lo * base_all[:, pk]
        base_sel = np.hstack([base_sel, base_p])
        n_norm = int(keep.sum())
        emerg_p = emerg[pl]
    base_k = pd.DataFrame(base_sel, index=df.index)
    base_later = base_k.shift(168).fillna(base_k)

    kmw = class_mw_per_util(cfg)
    scalers = {c: Scaler(df[c]) for c in ("ptf", "mef", "load_mwh")}
    load_today = df["load_plan"].fillna(df["load_mwh"]) if "load_plan" in df else naive(df["load_mwh"])
    opts = {"train_local": train_local, "q": 0.5, "penalty": penalty, "route": route,
            "cap": cfg.capacity_mw if route else df["facility_mw"].max()}
    pue_site = site_pue(df, cfg)[sites]
    weeks = df.index.tz_localize(None).to_period("W")
    out = {s: [] for s in range(len(sites))}
    for p, w in df.groupby(weeks):
        pools = {"training": {s: ks[s] * w["util_training"].sum() for s in range(len(sites))}}
        days = pd.Index(w.index.date)
        for d in days.unique():
            win = w[days >= d]
            today = pd.Index(win.index.date) == d
            if foresight == "perfect":
                price, load, fl = win["ptf"], win["load_mwh"], base_k.loc[win.index].to_numpy()
            else:
                price = np.where(today, win["ptf"], naive(df["ptf"]).reindex(win.index))
                load = np.where(today, load_today.reindex(win.index), naive(df["load_mwh"]).reindex(win.index))
                fl = np.where(today[:, None], base_k.loc[win.index].to_numpy(), base_later.loc[win.index].to_numpy())
            sig = make_signal(price, win["mef"], load, WEIGHTS, scalers, "mef")
            opts["pue"] = pue_site.loc[win.index].to_numpy().T
            if N1_PAIRS:  # cap: emergency limit, or the no-AI post-contingency flow if already higher (no worse)
                cf = [np.r_[a, b] for a, b in zip(coefs_k, coefs_k_extra)]
                capp = np.maximum(emerg_p[None, :], np.abs(fl[:, n_norm:]))
                lim_w = np.hstack([np.broadcast_to(lim_sel, (len(win), n_norm)), capp])
                u = solve_window(win, cfg, kmw, ks, cf, fl, lim_w, sig, pools, geo, opts)
            else:
                u = solve_window(win, cfg, kmw, ks, coefs_k, fl, lim_sel, sig, pools, geo, opts)
            n = today.sum()
            for s in range(len(sites)):
                out[s].append(pd.DataFrame({c: u[s][c][:n] for c in u[s]}, index=win.index[:n]))
                pools["training"][s] -= ks[s] * u[s]["training"][:n].sum()
            if geo:  # pooled training: keep per-site bookkeeping consistent with the pool
                tot = sum(pools["training"].values())
                share = ks / ks.sum()
                pools["training"] = {s: tot * share[s] for s in range(len(sites))}

    # site MW (facility) and network evaluation on actual flows
    site_mw = {}
    for s, name in enumerate(sites):
        pue = pue_site[name].to_numpy()
        u = pd.concat(out[s])
        if "interactive" not in u:
            u["interactive"] = df["util_interactive"].to_numpy()
        mw = sum((kmw[c][0] + kmw[c][1] * u[c].to_numpy()) * pue for c in FLEX + ("interactive",))
        site_mw[name] = mw * ks[s]
    flows = base_all + sum(np.outer(site_mw[n], coefs[i]) for i, n in enumerate(sites))
    return pd.DataFrame(site_mw, index=df.index), flows, limit


def unscheduled(df, cfg, net, buses, plants):
    H, pos = g.ptdf(net)
    vn = net.bus.loc[net.line["from_bus"], "vn_kv"].to_numpy()
    limit = np.sqrt(3) * vn * net.line["max_i_ka"].to_numpy() * net.line["parallel"].to_numpy()
    gen = pd.read_csv(sorted(g.RAW.glob("rt-gen_*.csv"))[-1])
    gen.index = pd.to_datetime(gen["date"], utc=True).dt.tz_convert("Europe/Istanbul")
    P0, follow = g.injections(net, buses, plants, gen.reindex(df.index), pos)
    base_all = P0 @ H.T
    limit, _ = g.line_limits(limit, base_all)  # LIMIT_PU x rating + base-case calibration
    pue_site = site_pue(df, cfg)
    site_mw = {s: (df["it_mw"] * pue_site[s]).to_numpy() * FLEET[s] * 1000 / cfg.capacity_mw for s in FLEET}
    flows = base_all + sum(np.outer(site_mw[s], follow @ H.T - H[:, pos[g.site_bus(buses, g.SITES[s])]])
                           for s in FLEET)
    return pd.DataFrame(site_mw, index=df.index), flows, limit


def summarize(name, site_mw, flows, limit, df, ref):
    r = g.congestion(flows, limit, name)
    tot = site_mw.sum(axis=1)
    west = site_mw[[c for c in ("Istanbul (Gebze)", "Ankara", "Izmir") if c in site_mw]].sum(axis=1)
    r.update({"fleet_twh": tot.sum() / 1e6,
              "west_share_pct": west.sum() / tot.sum() * 100,
              "cost_chg_pct": ((tot * df["ptf"]).sum() / (ref * df["ptf"]).sum() - 1) * 100,
              "co2_marginal_chg_pct": ((tot * df["mef"]).sum() / (ref * df["mef"]).sum() - 1) * 100,
              "system_peak_add_mw": (df["load_mwh"] + tot).max() - df["load_mwh"].max()})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["osm", "bilkent"], default="bilkent")
    ap.add_argument("--train-local", type=float, default=0.5, help="share of training work that must stay local")
    ap.add_argument("--foresight", choices=["perfect", "forecast"], default="forecast")
    ap.add_argument("--fleet", choices=list(FLEETS), default="mixed")
    ap.add_argument("--n1-pairs", default=None, help="JSON of [line, outage, ratio] pairs: N-1-aware scheduling")
    args = ap.parse_args()
    tag = args.fleet
    if args.n1_pairs:
        N1_PAIRS[:] = [(int(a), int(b)) for a, b, r in json.loads(Path(args.n1_pairs).read_text()) if r > N1_MARGIN]
        tag = f"{args.fleet}_n1sched"
        print(f"N-1-aware scheduling: {len(N1_PAIRS)} (line, outage) pairs", flush=True)
    FLEET.clear()
    FLEET.update(FLEETS[args.fleet])

    prefix = {"osm": "tr", "bilkent": "bilkent"}[args.model]
    net = pp.from_json(OUT / f"{prefix}_network.json")
    buses, plants = pd.read_csv(OUT / f"{prefix}_buses.csv"), pd.read_csv(OUT / f"{prefix}_plants.csv")
    plants = plants[plants["bus"].isin(net.bus.index)]
    cfg = DCConfig()
    df = load_inputs("base")

    u_mw, u_fl, limit = unscheduled(df, cfg, net, buses, plants)
    ref = u_mw.sum(axis=1)
    rows = [summarize("unscheduled", u_mw, u_fl, limit, df, ref)]
    for geo, route, label in [(False, False, "location-aware, time shifting only"),
                              (True, False, "+ move batch/training between sites"),
                              (True, True, "+ also route user requests between sites")]:
        mw, fl, limit = run(df, cfg, net, buses, plants, args.model, geo, args.train_local, args.foresight,
                            route=route)
        rows.append(summarize(label, mw, fl, limit, df, ref))
        print(f"  {label}: {rows[-1]['hours_any_line_over_100']} overloaded hours")
        if route:
            mw.to_csv(OUT / f"{args.model}_{tag}_geo_shift_sites.csv")
            geo_mw = mw
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{args.model}_{tag}_geo_shift.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.round(2).to_string(index=False))

    try:
        import matplotlib.pyplot as plt
        day = geo_mw.groupby(geo_mw.index.hour).mean()
        uday = u_mw.groupby(u_mw.index.hour).mean()
        west = [c for c in ("Istanbul (Gebze)", "Ankara", "Izmir") if c in geo_mw]
        east = [c for c in geo_mw.columns if c not in west]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(uday[west].sum(axis=1), "--", color="tab:red", label="west, unscheduled")
        ax.plot(day[west].sum(axis=1), color="tab:red", label="west, with geographic shifting")
        ax.plot(uday[east].sum(axis=1), "--", color="tab:blue", label="east, unscheduled")
        ax.plot(day[east].sum(axis=1), color="tab:blue", label="east, with geographic shifting")
        ax.set_xlabel("Hour (Istanbul)")
        ax.set_ylabel("Average MW")
        ax.set_title(f"Where the AI work runs - {net.name}")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(FIG / f"{args.model}_{tag}_geo_shift.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
