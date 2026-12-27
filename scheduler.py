"""Grid-aware scheduler for the AI data centre: moves flexible work to better hours,
balancing cost, marginal carbon and grid stress with adjustable weights.

Decision variables, per hour t (linear program):
  ub_t  batch utilisation         0 <= ub_t <= 1                work conserved per day   (deadline 24 h)
  ut_t  training utilisation      (1-cap)*base <= ut_t <= 1     work conserved per week
  ur_t  reasoning utilisation     (1-cut)*base <= ur_t <= base  cutting = shorter thinking
        (--shift-only fixes ur_t = base, so savings come only from moving work)
Interactive load is fixed. Facility power = servers x (idle + (peak-idle) x util) x PUE_t,
capped at the grid connection, or at the baseline peak with --peak-cap baseline.

Objective:  min  sum_t P_t * S_t  +  w_quality * q * (reasoning MWh cut)
  S_t = w_cost * price_t + w_carbon * carbon_t + w_stress * stress_t, each scaled 0..1.

Information (--foresight):
  perfect   the whole week's actual price, MEF and load are known (upper bound)
  forecast  rolling day-ahead: each day D is decided with the information an operator has
            at D-1: actual PTF for D (day-ahead market), EPIAS official load forecast (load-plan)
            for D, MEF from the season x hour table; later days of the week use a
            same-hour-last-week forecast. Only day D is committed, then the window rolls.
Results are always evaluated on actual prices, MEF, AEF and load.

Inputs : data/processed/hourly.csv, data/processed/dc_load_<scenario>.csv,
         data/raw/load-plan_<start>_<end>.csv (forecast mode)
Outputs: data/processed/scheduler_comparison.csv   strategies x {perfect, forecast} x {full, shift-only}
         data/processed/schedule_<run>.csv
         figures/scheduler_balanced.png

Usage:
  python scheduler.py                                  # full comparison table
  python scheduler.py --weights 0.5 0.3 0.2 --foresight forecast --peak-cap baseline
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from dc_load_model import DCConfig

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
FIG = ROOT / "figures"
FLEX = ("batch", "training", "reasoning")

RUNS = {  # name: (w_cost, w_carbon, w_stress, carbon signal)
    "cost only": (1, 0, 0, "mef"),
    "carbon only (MEF)": (0, 1, 0, "mef"),
    "carbon only (AEF)": (0, 1, 0, "aef"),
    "stress only": (0, 0, 1, "mef"),
    "balanced": (1 / 3, 1 / 3, 1 / 3, "mef"),
}


# ---------------------------------------------------------------- inputs and signals
def load_inputs(dc_scenario: str) -> pd.DataFrame:
    def read(path):
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Istanbul")
        return df
    grid, dc = read(OUT / "hourly.csv"), read(OUT / f"dc_load_{dc_scenario}.csv")
    df = dc.join(grid[["ptf", "mef", "aef", "load_mwh"]], how="inner").dropna(subset=["ptf", "mef", "aef"])
    plan = sorted(RAW.glob("load-plan_*.csv"))
    if plan:
        lp = pd.read_csv(plan[-1])
        lp.index = pd.to_datetime(lp["date"], utc=True).dt.tz_convert("Europe/Istanbul")
        df["load_plan"] = pd.to_numeric(lp["lep"], errors="coerce").reindex(df.index)
    return df


class Scaler:
    """0..1 scaling fixed from the year's 1st-99th percentiles (so forecasts use the same scale)."""
    def __init__(self, s: pd.Series):
        self.lo, self.hi = s.quantile(0.01), s.quantile(0.99)

    def __call__(self, s):
        return np.clip((np.asarray(s, dtype=float) - self.lo) / (self.hi - self.lo), 0, 1)


def make_signal(price, carbon, load, weights, scalers, carbon_key):
    wc, we, ws = weights
    return wc * scalers["ptf"](price) + we * scalers[carbon_key](carbon) + ws * scalers["load_mwh"](load)


def naive(s: pd.Series) -> pd.Series:
    """Same-hour-last-week forecast (first week falls back to the actual value)."""
    return s.shift(168).fillna(s)


# ---------------------------------------------------------------- LP
def class_mw_per_util(cfg: DCConfig):
    n_servers = cfg.capacity_mw / cfg.design_pue * 1000 / cfg.server_peak_kw
    idle_kw = cfg.server_peak_kw * cfg.server_idle_frac
    return {c: (n_servers * s * idle_kw / 1000, n_servers * s * (cfg.server_peak_kw - idle_kw) / 1000)
            for c, s in cfg.shares().items()}


def solve(w, cfg, k, signal, training_work, opts, sys_load=None):
    """One LP over the hours in w. Variable order: [ub (T), ut (T), ur (T)] (+ z in fleet-aware mode).

    Fleet-aware mode (opts['fleet_k'] set): the data centre stands for a fleet of fleet_k identical
    sites that all follow this schedule. z is the peak of system load + fleet load over the window,
    and the objective adds peak_weight * z / fleet_k, so the fleet does not create a new system peak
    by crowding into the same cheap or clean hours."""
    T = len(w)
    fleet = opts.get("fleet_k")
    pue = w["pue"].to_numpy()
    slope = {c: k[c][1] * pue for c in FLEX}
    base = {c: w[f"util_{c}"].to_numpy() for c in FLEX}
    cut = 0.0 if opts["shift_only"] else cfg.reasoning_max_cut

    c_obj = np.concatenate([slope["batch"] * signal, slope["training"] * signal,
                            slope["reasoning"] * (signal - opts["w_quality"] * opts["q"])])
    bounds = ([(0, 1)] * T
              + [((1 - cfg.training_max_cap) * b, 1) for b in base["training"]]
              + [((1 - cut) * b, b) for b in base["reasoning"]])

    days = pd.Index(w.index.date)
    day_ids = {d: i for i, d in enumerate(days.unique())}
    A_eq = lil_matrix((len(day_ids) + 1, 3 * T))
    b_eq = np.zeros(len(day_ids) + 1)
    for t, d in enumerate(days):
        A_eq[day_ids[d], t] = 1
        b_eq[day_ids[d]] += base["batch"][t]
    A_eq[len(day_ids), T:2 * T] = 1
    b_eq[len(day_ids)] = training_work

    fixed = w["fac_interactive_mw"].to_numpy() + sum(k[c][0] * pue for c in FLEX)
    A_ub = lil_matrix((T, 3 * T))
    for t in range(T):
        A_ub[t, t], A_ub[t, T + t], A_ub[t, 2 * T + t] = slope["batch"][t], slope["training"][t], slope["reasoning"][t]
    b_ub = np.minimum(opts["cap_mw"], cfg.capacity_mw) - fixed

    if fleet:
        # add z: sys_t + fleet * (fixed_t + sum slope*u) <= z
        c_obj = np.append(c_obj, opts["peak_weight"] / fleet)
        bounds.append((None, None))
        A_eq.resize((A_eq.shape[0], 3 * T + 1))
        A_ub.resize((T, 3 * T + 1))
        rows = lil_matrix((T, 3 * T + 1))
        for t in range(T):
            rows[t, t], rows[t, T + t], rows[t, 2 * T + t] = (fleet * slope["batch"][t], fleet * slope["training"][t],
                                                             fleet * slope["reasoning"][t])
            rows[t, 3 * T] = -1
        from scipy.sparse import vstack
        A_ub = vstack([A_ub.tocsr(), rows.tocsr()])
        b_ub = np.concatenate([b_ub, -np.asarray(sys_load) - fleet * fixed])

    grid = opts.get("grid")
    if grid is not None:
        # Location-aware mode: line flows stay within ratings (soft, with overload slack s >= 0).
        # flow_tl = base_tl + coef_l * K * P_t, P_t = fixed_t + sum_c slope_ct * u_ct  (K = sites in fleet)
        from scipy.sparse import coo_matrix, hstack, vstack
        base_fl, coef, limit, K = grid["base"], grid["coef"], grid["limit"], grid["k"]
        L = len(coef)
        nv = A_ub.shape[1]
        r, c, v = [], [], []
        b_up, b_dn = [], []
        row = 0
        for t in range(T):
            for l in range(L):
                g = coef[l] * K
                for j, cls in enumerate(FLEX):  # +flow <= limit + s  and  -flow <= limit + s
                    r += [row, row + 1]
                    c += [j * T + t, j * T + t]
                    v += [g * slope[cls][t], -g * slope[cls][t]]
                r += [row, row + 1]
                c += [nv + t * L + l, nv + t * L + l]
                v += [-1, -1]
                b_up.append(limit[l] - base_fl[t, l] - g * fixed[t])
                b_dn.append(limit[l] + base_fl[t, l] + g * fixed[t])
                row += 2
        G = coo_matrix((v, (r, c)), shape=(row, nv + T * L))
        A_ub = vstack([hstack([A_ub.tocsr(), coo_matrix((A_ub.shape[0], T * L))]), G])
        A_eq = hstack([A_eq.tocsr(), coo_matrix((A_eq.shape[0], T * L))])
        b_ub = np.concatenate([b_ub, np.ravel(np.column_stack([b_up, b_dn]))])
        c_obj = np.concatenate([c_obj, np.full(T * L, grid["penalty"] / K)])
        bounds = bounds + [(0, None)] * (T * L)

    res = linprog(c_obj, A_ub=A_ub.tocsr(), b_ub=b_ub, A_eq=A_eq.tocsr(), b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed at {w.index[0]}: {res.message}")
    return res.x[:T], res.x[T:2 * T], res.x[2 * T:3 * T]


def to_frame(w, k, ub, ut, ur):
    out = pd.DataFrame(index=w.index)
    pue = w["pue"].to_numpy()
    for c, u in zip(FLEX, (ub, ut, ur)):
        out[f"sched_util_{c}"] = u
        out[f"sched_fac_{c}_mw"] = (k[c][0] + k[c][1] * u) * pue
    out["sched_facility_mw"] = w["fac_interactive_mw"] + out[[f"sched_fac_{c}_mw" for c in FLEX]].sum(axis=1)
    return out


def schedule(df, cfg, weights, carbon="mef", foresight="perfect", shift_only=False,
             peak_cap=None, w_quality=1.0, q=0.5, fleet_k=None, peak_weight=50.0, grid=None):
    """grid (optional, location-aware mode): dict with
         base    DataFrame (hours x lines) of line flows without the AI fleet, MW (TSO forecast)
         coef    array (lines,): flow change per MW of total fleet load (PTDF at the sites, net of
                 the plants that follow demand)
         limit   array (lines,): line ratings, MW
         k       number of sites in the fleet (fleet MW = k x this data centre's MW)
         penalty objective weight per MW of overload (per data centre)
       Only lines that can come within 10% of their rating are kept as constraints."""
    k = class_mw_per_util(cfg)
    opts = {"shift_only": shift_only, "w_quality": w_quality, "q": q,
            "cap_mw": peak_cap if peak_cap else cfg.capacity_mw, "fleet_k": fleet_k, "peak_weight": peak_weight}
    scalers = {c: Scaler(df[c]) for c in ("ptf", "mef", "aef", "load_mwh")}
    weeks = df.index.tz_localize(None).to_period("W")
    parts = []
    if grid is not None:
        reach = grid["base"].abs().max().to_numpy() + np.abs(grid["coef"]) * grid["k"] * cfg.capacity_mw
        keep = reach > 0.9 * grid["limit"]
        base_all = grid["base"].loc[:, keep]
        gsel = {"coef": grid["coef"][keep], "limit": grid["limit"][keep], "k": grid["k"],
                "penalty": grid.get("penalty", 20.0)}
        base_later = base_all.shift(168).fillna(base_all)  # same-hour-last-week forecast

    if foresight == "perfect":
        sig = make_signal(df["ptf"], df[carbon], df["load_mwh"], weights, scalers, carbon)
        for p, w in df.groupby(weeks):
            if grid is not None:
                opts["grid"] = {**gsel, "base": base_all.loc[w.index].to_numpy()}
            ub, ut, ur = solve(w, cfg, k, sig[weeks == p], w["util_training"].sum(), opts,
                               sys_load=w["load_mwh"].to_numpy())
            parts.append(to_frame(w, k, ub, ut, ur))
        return df.join(pd.concat(parts))

    # rolling day-ahead with forecasts
    load_today = df["load_plan"].fillna(df["load_mwh"]) if "load_plan" in df else naive(df["load_mwh"])
    price_later, load_later = naive(df["ptf"]), naive(df["load_mwh"])
    for p, w in df.groupby(weeks):
        remaining = w["util_training"].sum()
        days = pd.Index(w.index.date)
        for d in days.unique():
            win = w[days >= d]
            today = pd.Index(win.index.date) == d
            price = np.where(today, win["ptf"], price_later.reindex(win.index))
            load = np.where(today, load_today.reindex(win.index), load_later.reindex(win.index))
            sig = make_signal(price, win[carbon], load, weights, scalers, carbon)
            if grid is not None:  # TSO day-ahead flow forecast for D, naive for later days
                fl = np.where(today[:, None], base_all.loc[win.index].to_numpy(),
                              base_later.loc[win.index].to_numpy())
                opts["grid"] = {**gsel, "base": fl}
            ub, ut, ur = solve(win, cfg, k, sig, remaining, opts, sys_load=load)
            n = today.sum()
            parts.append(to_frame(win.iloc[:n], k, ub[:n], ut[:n], ur[:n]))
            remaining -= ut[:n].sum()
    return df.join(pd.concat(parts))


# ---------------------------------------------------------------- evaluation
def metrics(df, col):
    p = df[col]
    top = df["load_mwh"].nlargest(100).index  # 100 most stressed system hours
    return {"energy_gwh": p.sum() / 1000, "cost_mtry": (p * df["ptf"]).sum() / 1e6,
            "co2_marginal_kt": (p * df["mef"]).sum() / 1000, "co2_average_kt": (p * df["aef"]).sum() / 1000,
            "mw_in_top100_stress_hours": p.loc[top].mean(), "peak_mw": p.max()}


CHANGES = {"cost_mtry": "cost_chg_pct", "co2_marginal_kt": "co2_marginal_chg_pct",
           "co2_average_kt": "co2_average_chg_pct", "mw_in_top100_stress_hours": "stress_chg_pct",
           "energy_gwh": "energy_chg_pct"}


def evaluate(s, base):
    m = metrics(s, "sched_facility_mw")
    m.update({label: (m[k] / base[k] - 1) * 100 for k, label in CHANGES.items()})
    m["reasoning_cut_pct"] = (1 - s["sched_fac_reasoning_mw"].sum() / s["fac_reasoning_mw"].sum()) * 100
    return m


def compare(df, cfg, runs, peak_cap, w_quality, q):
    base = metrics(df, "facility_mw")
    rows = [{"run": "baseline (no scheduling)", "foresight": "-", "mode": "-", **base}]
    saved = {}
    for name, (wc, we, ws, carbon) in runs.items():
        for foresight in ("perfect", "forecast"):
            for shift_only in (False, True):
                s = schedule(df, cfg, (wc, we, ws), carbon, foresight, shift_only, peak_cap, w_quality, q)
                mode = "shift only" if shift_only else "shift + reasoning cut"
                rows.append({"run": name, "foresight": foresight, "mode": mode, **evaluate(s, base)})
                if foresight == "forecast" and not shift_only:
                    saved[name] = s
                print(f"  {name:20s} {foresight:8s} {mode}")
    return pd.DataFrame(rows), saved


def plot(s: pd.DataFrame, name: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    week = s.loc[s.index[0] + pd.Timedelta(days=150):].iloc[:168]
    fig, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(week.index, week["facility_mw"], label="baseline", color="grey")
    ax1.plot(week.index, week["sched_facility_mw"], label=f"scheduled ({name}, day-ahead forecast)", color="tab:green")
    ax1.set_ylabel("Data-centre MW")
    ax2 = ax1.twinx()
    ax2.plot(week.index, week["ptf"], color="tab:orange", alpha=0.4, label="PTF price")
    ax2.set_ylabel("TRY/MWh")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax1.set_title(f"Scheduler: one week, {name}")
    plt.tight_layout()
    plt.savefig(FIG / f"scheduler_{name.split()[0]}.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dc-scenario", default="base")
    ap.add_argument("--weights", nargs=3, type=float, metavar=("COST", "CARBON", "STRESS"))
    ap.add_argument("--carbon", choices=["mef", "aef"], default="mef")
    ap.add_argument("--peak-cap", default="baseline",
                    help="'baseline' = never exceed the unscheduled annual peak; 'none'; or a MW value")
    ap.add_argument("--w-quality", type=float, default=1.0, help="weight on reasoning quality loss")
    ap.add_argument("--q", type=float, default=0.5, help="quality cost per MWh cut, in signal units (0..1)")
    args = ap.parse_args()

    cfg = DCConfig()
    df = load_inputs(args.dc_scenario)
    peak_cap = {"baseline": df["facility_mw"].max(), "none": None}.get(args.peak_cap)
    if peak_cap is None and args.peak_cap not in ("none",):
        peak_cap = float(args.peak_cap)
    print(f"peak cap: {peak_cap if peak_cap else 'grid connection'} MW")

    runs = {"custom": (*args.weights, args.carbon)} if args.weights else RUNS
    table, saved = compare(df, cfg, runs, peak_cap, args.w_quality, args.q)
    table.to_csv(OUT / "scheduler_comparison.csv", index=False)
    cols = ["run", "foresight", "mode", "cost_chg_pct", "co2_marginal_chg_pct", "co2_average_chg_pct",
            "stress_chg_pct", "energy_chg_pct", "peak_mw", "reasoning_cut_pct"]
    pd.set_option("display.width", 220)
    print(table[cols].round(2).to_string(index=False))
    for name, s in saved.items():
        s.to_csv(OUT / f"schedule_{name.split()[0]}.csv")
    plot(saved.get("balanced", next(iter(saved.values()))), "balanced" if "balanced" in saved else "custom")


if __name__ == "__main__":
    main()
