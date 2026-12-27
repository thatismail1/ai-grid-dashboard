"""Methods, data sources, assumptions, limitations, reproduction."""
import streamlit as st

from lib import i18n
from lib.grid import grid
from lib.theme import page_header

page_header("📚 " + i18n.t("methods"),
            "Tüm sonuçlar açık verilerle ve aşağıdaki varsayımlarla üretildi." if i18n.lang() else
            "Every result comes from open data and the assumptions below.")

st.markdown("""
#### Data sources
| Data | Source | Use |
|---|---|---|
| Hourly generation by fuel, consumption, day-ahead price (PTF), load forecast, unlicensed generation, 2025 | [EPİAŞ Transparency Platform](https://seffaflik.epias.com.tr/) via `eptr2` | Carbon, prices, demand, dispatch |
| LLM request trace (Azure OpenAI, 121 days) | [BurstGPT](https://github.com/HPMLL/BurstGPT), Wang et al., KDD '25, CC-BY-4.0 | Data-centre demand shape |
| Hourly temperature 2025 for every node and site | ERA5 via [Open-Meteo archive](https://open-meteo.com/) | Cooling efficiency (PUE) |
| Turkish 400 kV network, 116 nodes, 189 lines, node demand | Peker, Kocaman & Kara (2018), [doi:10.17632/dv3vjnwwf9.1](https://doi.org/10.17632/dv3vjnwwf9.1), CC BY 4.0 | Power flow, hosting capacity |
| LLM energy per token | Own measurements (Ollama, NVML) and [ML.ENERGY](https://ml.energy/leaderboard) | Calibration |

#### Methods
- **Marginal emission factor**: Siler-Evans et al. (2012) regression of hourly ΔCO₂ on Δdispatchable generation,
  per season × 4-hour block, 95% confidence intervals; ±15% emission-factor sensitivity.
- **Load model**: workload utilisation → DGX H100-class servers (10.2 kW, 30% idle) → IT MW × PUE(temperature).
- **Scheduler**: weekly linear programs (HiGHS); batch work conserved per day, training per week (≤ 30% power cap),
  reasoning shortened ≤ 50% with a quality penalty; day-ahead forecast mode uses only information available the day
  before. Weights chosen by a 66-point search (maximin of normalised gains).
- **Grid**: DC power flow with a PTDF matrix; extra AI energy supplied by dam hydro and gas (63/37, from the 2025
  dispatch check). Location-aware scheduling adds every line's limit (soft). The
  day-ahead line-flow forecasts are **simulated**: that day's reconstructed flows, then the same hour one week earlier.
- **Optimal siting**: a mixed-integer linear program that minimises the highest line loading over all 8,760 hours.
- **Equal service**: the headline savings (−1.7% cost, −2.8% CO₂) shorten no reasoning. Results on the Scheduler lab,
  National scale and Fleet strategies pages allow up to 50% shorter reasoning unless stated otherwise.
- **Hosting capacity**: largest AI size at a node with no overload in any hour of 2025, unscheduled, local PUE.
""")

gr = grid()
if gr is not None:
    cal = gr.lines[gr.lines["calibrated"]]
    import tr_grid_case as g
    st.markdown(f"#### Line limits and calibration ({len(cal)} of {len(gr.lines)} lines calibrated)")
    st.markdown(f"Lines may be loaded up to **{g.LIMIT_PU:.0%} of their thermal rating** (a planning "
                "margin; it does not replace the N-1 check below). A line is *overloaded* above this limit.")
    st.markdown("The 2016-based network overloads a few lines under 2025 demand even without any AI (new lines built "
                "since 2016 are missing). Those lines get a limit of 1.05 × their highest reconstructed 2025 flow, so AI impacts "
                "are measured on a feasible 2025 grid.")
    st.dataframe(cal[["from", "to", "original_rating_mw", "rating_mw"]].rename(
        columns={"original_rating_mw": "thermal rating MW", "rating_mw": "limit used MW"}).round(0),
        hide_index=True, width="stretch")

st.markdown("""
#### Security check (N-1: one line out of service)
| 5 GW fleet | Hours with new N-1 violations, compared with no AI |
|---|---|
| Greedy siting | 464 |
| Optimal siting | 37 |
| N-1-aware optimal siting | 0 |

The emergency limit is 100% of the rating. The model grid without any AI already fails N-1 in 75% of hours, so this shows
only what AI adds; it does not show that the grid is N-1 secure.

#### Key assumptions and limitations
- 2016 network topology updated with 2025 generation; no 154 kV, no imports/exports.
- Line flows are reconstructed from national 2025 data, not measured. N-1 is checked only as the change AI causes.
- A "site" is a cluster of data centres at one grid node; all sites share the same workload shape.
- 5 GW is a 2030s scenario, not today's Turkish data-centre load.
- At GW scale prices and marginal plants would change; 2025 values are kept fixed (first-order estimate).
- Marginal factors are estimated and evaluated on the same year (2025); an out-of-sample test on 2024 is pending.
- Request routing assumes any site can serve any request (Turkey-wide latency ~15–35 ms); data-residency or model
  availability limits are not modelled.
- Battery sizing: recharge only when lines have room, 90% round-trip efficiency, no degradation or revenue.

#### Reproduce (run in the project folder)
""")
st.code("""python pull_epias.py --start 2025-01-01 --end 2025-12-31
python marginal_carbon.py
python fetch_weather.py
python trace_profile.py
python dc_load_model.py
python scheduler.py
python weight_search.py
python national_scenario.py
python build_bilkent_network.py
python fetch_weather_nodes.py
python tr_grid_case.py --model bilkent
python hosting_capacity.py
python geo_scheduler.py --model bilkent --fleet west-heavy
python geo_scheduler.py --model bilkent --fleet mixed
python geo_scheduler.py --model bilkent --fleet hosting-based
python battery_sizing.py
python app_precompute.py
python -m streamlit run app.py""", language="powershell")
