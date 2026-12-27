# AI Data Centres & the Turkish Grid: dashboard

Interactive dashboard for an IS 710 Energy Informatics (METU) term project. It shows where a fleet of
AI data centres could be placed on Turkey's 400 kV grid, and when flexible work could run.

## Run it on your computer

Python 3.13:

    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud

Repository: this one. Main file: `app.py`. Python version (advanced settings): 3.13. No secrets needed.

## Limits

This is a research model, not an operational tool. Line flows are reconstructed, not measured. Forecasts are
simulated. The grid model is from 2016, updated with 2025 generation. See "Methods & assumptions" in the app.

## Data

This folder holds processed results and four hourly 2025 input files (generation, load plan and weather).
Sources: EPİAŞ Transparency Platform; Bilkent 116-node network (doi:10.17632/dv3vjnwwf9.1);
BurstGPT (https://github.com/HPMLL/BurstGPT); weather data. Each source has its own terms of use.
