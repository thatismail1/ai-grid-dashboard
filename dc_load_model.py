"""Bottom-up hourly load model of an AI data centre, aligned to the EPIAS hours.

Chain:  workload demand -> GPU server utilisation -> IT power -> x PUE -> facility MW

Workload classes and their flexibility (used later by the scheduler):
  interactive  chat / API inference, latency-critical       -> FIXED
  reasoning    long-thinking inference                       -> DEGRADABLE (shorter thinking budget)
  batch        offline inference: summaries, evals, embeds   -> DEFERRABLE within `batch_deadline_h`
  training     model training / fine-tuning                  -> SLOWABLE (power-capped, energy made up later)

Inputs : data/processed/hourly.csv   (from marginal_carbon.py; gives the hour index, load, AEF, MEF, price)
Outputs: data/processed/dc_load_<scenario>.csv   hourly MW by class, fixed vs flexible, facility MW
         data/processed/dc_summary_<scenario>.txt energy, peak, grid share, CO2 (AEF vs MEF), cost
         figures/dc_load_<scenario>.png           typical week + average day

All parameters are assumptions documented in DCConfig; override them from the CLI or by
editing a scenario. Calibrate `*_wh_per_req` later with your own LLM measurements.

Usage:
  python dc_load_model.py                                   # 100 MW base scenario
  python dc_load_model.py --capacity-mw 300 --scenario big --training-share 0.6
"""
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "processed"
FIG = ROOT / "figures"
CLASSES = ["interactive", "reasoning", "batch", "training"]


@dataclass
class DCConfig:
    capacity_mw: float = 100.0        # facility grid connection (peak facility power)
    design_pue: float = 1.30          # PUE at design (hottest) conditions, sizes the IT load
    # GPU server: NVIDIA DGX H100 class, 8 GPUs, ~10.2 kW max (NVIDIA spec sheet)
    server_peak_kw: float = 10.2
    server_idle_frac: float = 0.30    # idle draw as share of peak (typical GPU servers 20-35%)
    # Share of servers allocated to each class (EcoServe: batch up to 55% of serving capacity)
    training_share: float = 0.40
    interactive_share: float = 0.30
    reasoning_share: float = 0.10
    batch_share: float = 0.20
    # Utilisation assumptions
    training_util: float = 0.90       # synchronous training runs near full power
    training_dip_prob: float = 0.02   # share of hours with checkpoint / failure restarts
    interactive_min_util: float = 0.30
    interactive_max_util: float = 0.85
    batch_util: float = 0.70          # unscheduled baseline: batch runs flat whenever queued
    weekend_factor: float = 0.85      # interactive demand on Sat/Sun
    # Flexibility limits (used by the scheduler)
    batch_deadline_h: int = 24
    reasoning_max_cut: float = 0.50   # reasoning energy can be cut up to 50% by shorter budgets
    training_max_cap: float = 0.30    # training power can be capped by up to 30%
    # Cooling: PUE rises with outdoor temperature (simple linear model, Ankara-like climate)
    pue_base: float = 1.12
    pue_per_degc: float = 0.006       # per degC above 15 degC
    seed: int = 42

    def shares(self):
        s = {c: getattr(self, f"{c}_share") for c in CLASSES}
        total = sum(s.values())
        return {c: v / total for c, v in s.items()}


def ambient_temp(idx: pd.DatetimeIndex, site: str = "ankara") -> np.ndarray:
    """Hourly outdoor temperature (degC). Uses ERA5 data from fetch_weather.py when present,
    otherwise falls back to a synthetic Ankara-like seasonal + daily cycle."""
    files = sorted((ROOT / "data" / "raw").glob(f"weather_{site}_*.csv"))
    if files:
        w = pd.read_csv(files[-1])
        w["date"] = pd.to_datetime(w["date"], utc=True).dt.tz_convert("Europe/Istanbul")
        t = w.set_index("date")["temp_c"].reindex(idx).interpolate(limit_direction="both")
        print(f"  temperature: {files[-1].name}")
        return t.to_numpy()
    print("  temperature: synthetic (run fetch_weather.py for real data)")
    doy = idx.dayofyear.to_numpy()
    hod = idx.hour.to_numpy()
    return 12 + 11 * np.cos(2 * np.pi * (doy - 200) / 365) + 6 * np.cos(2 * np.pi * (hod - 15) / 24)


def diurnal_demand(idx: pd.DatetimeIndex) -> np.ndarray:
    """Normalised (0..1) interactive AI demand by Istanbul hour.
    Two humps: European/Turkish working day (peak ~14h) and the US afternoon (~21h TR time),
    a night trough around 05h. Shape is an assumption; replace with a real trace if available
    (e.g. Azure LLM inference traces)."""
    h = idx.hour.to_numpy() + 0.5
    eu = np.exp(-((h - 14) ** 2) / (2 * 3.5 ** 2))
    us = 0.8 * np.exp(-((h - 21) ** 2) / (2 * 3.0 ** 2))
    shape = eu + us
    return (shape - shape.min()) / (shape.max() - shape.min())


def load_trace_profile():
    """Hourly shapes and weekend factor from trace_profile.py (BurstGPT), or None."""
    path = OUT / "burstgpt_profile.csv"
    if not path.exists():
        return None
    prof = pd.read_csv(path, index_col="hour").reindex(range(24))
    meta = (OUT / "burstgpt_meta.txt").read_text(encoding="utf-8")
    weekend_factor = float(meta.split("weekend_factor=")[1].split()[0])
    return prof, weekend_factor


def build(idx: pd.DatetimeIndex, cfg: DCConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    shares = cfg.shares()
    it_capacity_mw = cfg.capacity_mw / cfg.design_pue
    n_servers = it_capacity_mw * 1000 / cfg.server_peak_kw
    n = len(idx)

    trace = load_trace_profile()
    hours = idx.hour.to_numpy()
    if trace is not None:
        prof, weekend_factor = trace
        demand = prof["conv_shape"].to_numpy()[hours]
        batch_rel = prof["api_rel"].to_numpy()[hours]
        print(f"  demand shape: BurstGPT trace (weekend factor {weekend_factor:.2f})")
    else:
        demand, batch_rel, weekend_factor = diurnal_demand(idx), np.ones(n), cfg.weekend_factor
        print("  demand shape: synthetic (run trace_profile.py for the BurstGPT trace)")
    weekend = np.where(idx.dayofweek.to_numpy() >= 5, weekend_factor, 1.0)
    noise = lambda sd: rng.normal(0, sd, n)

    util = {}
    util["interactive"] = np.clip(
        (cfg.interactive_min_util + (cfg.interactive_max_util - cfg.interactive_min_util) * demand) * weekend
        + noise(0.03), 0.05, 1.0)
    # reasoning follows the same users, with a bit more variance
    util["reasoning"] = np.clip(util["interactive"] * 0.95 + noise(0.05), 0.05, 1.0)
    # unscheduled baseline: batch/API work arrives with the API-traffic shape
    util["batch"] = np.clip(cfg.batch_util * batch_rel + noise(0.05), 0.0, 1.0)
    dips = rng.random(n) < cfg.training_dip_prob
    util["training"] = np.clip(np.where(dips, 0.35, cfg.training_util) + noise(0.02), 0.0, 1.0)

    df = pd.DataFrame(index=idx)
    idle_kw = cfg.server_peak_kw * cfg.server_idle_frac
    for c in CLASSES:
        servers = n_servers * shares[c]
        it_kw = servers * (idle_kw + (cfg.server_peak_kw - idle_kw) * util[c])
        df[f"util_{c}"] = util[c]
        df[f"it_{c}_mw"] = it_kw / 1000

    df["temp_c"] = ambient_temp(idx)
    df["pue"] = cfg.pue_base + cfg.pue_per_degc * np.clip(df["temp_c"] - 15, 0, None)
    df["it_mw"] = df[[f"it_{c}_mw" for c in CLASSES]].sum(axis=1)
    for c in CLASSES:
        df[f"fac_{c}_mw"] = df[f"it_{c}_mw"] * df["pue"]
    df["facility_mw"] = df["it_mw"] * df["pue"]

    # flexibility the scheduler may use each hour (facility MW that can be removed now)
    df["fixed_mw"] = df["fac_interactive_mw"] + df["fac_reasoning_mw"] * (1 - cfg.reasoning_max_cut) \
        + df["fac_training_mw"] * (1 - cfg.training_max_cap)
    df["flex_mw"] = df["facility_mw"] - df["fixed_mw"]
    return df


def summarize(dc: pd.DataFrame, grid: pd.DataFrame, cfg: DCConfig) -> list:
    g = grid.join(dc[["facility_mw"]], how="inner")
    mwh = g["facility_mw"].sum()  # hourly data: MW x 1 h = MWh
    peak_hour = g["load_mwh"].idxmax()
    co2_aef = (g["facility_mw"] * g["aef"]).sum()
    co2_mef = (g["facility_mw"] * g["mef"]).sum()
    cost = (g["facility_mw"] * g["ptf"]).sum()
    by_class = {c: dc[f"fac_{c}_mw"].sum() / mwh for c in CLASSES}
    return [
        f"Config: {asdict(cfg)}",
        f"Servers: {cfg.capacity_mw / cfg.design_pue * 1000 / cfg.server_peak_kw:,.0f} "
        f"(~{cfg.capacity_mw / cfg.design_pue * 1000 / cfg.server_peak_kw * 8:,.0f} GPUs)",
        f"Annual energy: {mwh / 1000:,.1f} GWh  (load factor {g['facility_mw'].mean() / cfg.capacity_mw:.0%})",
        f"Energy by class: " + ", ".join(f"{c} {v:.0%}" for c, v in by_class.items()),
        f"Facility MW: mean {g['facility_mw'].mean():.1f}, min {g['facility_mw'].min():.1f}, "
        f"max {g['facility_mw'].max():.1f}; mean PUE {dc['pue'].mean():.3f}",
        f"Share of Turkish consumption: {mwh / g['load_mwh'].sum():.2%} of energy; "
        f"{g.loc[peak_hour, 'facility_mw'] / g.loc[peak_hour, 'load_mwh']:.2%} at system peak "
        f"({peak_hour:%Y-%m-%d %H:00}, {g.loc[peak_hour, 'load_mwh']:,.0f} MWh)",
        f"Flexible MW (can be removed in an hour): mean {dc['flex_mw'].mean():.1f} "
        f"({dc['flex_mw'].mean() / dc['facility_mw'].mean():.0%} of load)",
        f"CO2 with average factor (AEF): {co2_aef / 1000:,.1f} kt",
        f"CO2 with marginal factor (MEF): {co2_mef / 1000:,.1f} kt  "
        f"({co2_mef / co2_aef - 1:+.0%} vs AEF)",
        f"Electricity cost at PTF: {cost / 1e6:,.0f} million TRY "
        f"(avg {cost / mwh:,.0f} TRY/MWh vs grid avg {g['ptf'].mean():,.0f})",
    ]


def plot(dc: pd.DataFrame, name: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping figure")
        return
    cols = [f"fac_{c}_mw" for c in CLASSES]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
    week = dc.loc[dc.index[0] + pd.Timedelta(days=150):].iloc[:168]
    a.stackplot(week.index, *(week[c] for c in cols), labels=CLASSES)
    a.set_title("Typical week (facility MW by workload)")
    a.set_ylabel("MW")
    a.legend(loc="lower left", fontsize=8)
    day = dc.groupby(dc.index.hour)[cols].mean()
    b.stackplot(day.index, *(day[c] for c in cols))
    b.set_title("Average day")
    b.set_xlabel("Hour (Europe/Istanbul)")
    plt.tight_layout()
    plt.savefig(FIG / f"dc_load_{name}.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="base")
    for field, default in asdict(DCConfig()).items():
        ap.add_argument(f"--{field.replace('_', '-')}", type=type(default), default=default)
    args = vars(ap.parse_args())
    name = args.pop("scenario")
    cfg = DCConfig(**args)

    grid = pd.read_csv(OUT / "hourly.csv", index_col=0)
    grid.index = pd.to_datetime(grid.index, utc=True).tz_convert("Europe/Istanbul")
    dc = build(grid.index, cfg)

    FIG.mkdir(parents=True, exist_ok=True)
    dc.to_csv(OUT / f"dc_load_{name}.csv")
    lines = summarize(dc, grid, cfg)
    (OUT / f"dc_summary_{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    plot(dc, name)


if __name__ == "__main__":
    main()
