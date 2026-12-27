"""Paths and cached loaders for the precomputed results. Missing files show a friendly message
naming the script that creates them, instead of a traceback."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
if str(ROOT) not in sys.path:  # so pages can import the analysis modules
    sys.path.insert(0, str(ROOT))

# file -> script that produces it
SOURCES = {
    "hourly.csv": "marginal_carbon.py", "mef_bins.csv": "marginal_carbon.py",
    "sensitivity.csv": "marginal_carbon.py", "dc_load_base.csv": "dc_load_model.py",
    "burstgpt_profile.csv": "trace_profile.py", "scheduler_comparison.csv": "scheduler.py",
    "weight_search.csv": "weight_search.py", "national_scenario.csv": "national_scenario.py",
    "bilkent_grid_case.csv": "tr_grid_case.py --model bilkent",
    "bilkent_site_screen.csv": "tr_grid_case.py --model bilkent",
    "hosting_capacity.csv": "hosting_capacity.py", "battery_sizing.csv": "battery_sizing.py",
    "energy_measurements.csv": "measure_energy.py", "energy_fit.json": "measure_energy.py",
    "bilkent_buses.csv": "build_bilkent_network.py", "bilkent_plants.csv": "build_bilkent_network.py",
    "bilkent_network.json": "build_bilkent_network.py",
}
FLEETS = ["west-heavy", "mixed", "hosting-based", "optimal", "optimal-n1"]
STRATEGIES = ["unscheduled", "location-aware", "moving-work", "request-routing"]


def missing(name: str) -> bool:
    """True (and an info box) if a processed file is missing."""
    path = PROC / name
    if path.exists():
        return False
    script = SOURCES.get(name, "the analysis scripts")
    if name.startswith("app_sites_"):
        script = "app_precompute.py"
    elif name.startswith("bilkent_") and "geo_shift" in name:
        script = "geo_scheduler.py --model bilkent --fleet <fleet>"
    st.info(f"`{name}` not found. Run `python {script}` in the project folder first.")
    return True


def _time_index(df: pd.DataFrame) -> pd.DataFrame:
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Istanbul")
    return df


@st.cache_data(show_spinner=False)
def _read_csv(name: str, time_index: bool, mtime: float) -> pd.DataFrame:
    path = PROC / name
    if time_index:
        return _time_index(pd.read_csv(path, index_col=0))
    return pd.read_csv(path)


def csv(name: str, time_index: bool = False) -> pd.DataFrame | None:
    """Cached read; a missing file is never cached, and a rewritten file is re-read (mtime in the key)."""
    path = PROC / name
    if not path.exists():
        return None
    return _read_csv(name, time_index, path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def energy_fit() -> dict | None:
    path = PROC / "energy_fit.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data(show_spinner=False)
def weather_nodes() -> pd.DataFrame | None:
    files = sorted(RAW.glob("weather_nodes_*.csv"))
    if not files:
        return None
    w = pd.read_csv(files[-1])
    w.index = pd.to_datetime(w["date"], utc=True).dt.tz_convert("Europe/Istanbul")
    return w.drop(columns="date")


def sites_file(fleet: str, strategy: str) -> pd.DataFrame | None:
    """Hourly MW per site for a preset fleet and strategy."""
    df = csv(f"app_sites_{fleet}_{strategy}.csv", time_index=True)
    if df is None and strategy == "request-routing":  # geo_scheduler.py output has the same content
        df = csv(f"bilkent_{fleet}_geo_shift_sites.csv", time_index=True)
    return df


def download(df: pd.DataFrame, name: str, label: str = "CSV"):
    st.download_button(f"⬇ {label}", df.to_csv(index=False).encode("utf-8"), file_name=name,
                       mime="text/csv", key=f"dl_{name}")
