"""AI Data Centres & the Turkish Grid - Streamlit app (IS 710 Energy Informatics, METU).

Run (Windows PowerShell):  python -m streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="AI Data Centres & the Turkish Grid", page_icon="⚡", layout="wide")

from lib.i18n import t  # noqa: E402  (after set_page_config)
from lib.theme import CSS  # noqa: E402

st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.radio("🌐 Language / Dil", ["EN", "TR"], horizontal=True, key="lang")
st.session_state["_how_label"] = t("how")

pages = [
    st.Page("pages/overview.py", title=t("overview"), icon="🏠", default=True),
    st.Page("pages/explorer.py", title=t("explorer"), icon="🗺️"),
    st.Page("pages/carbon.py", title=t("carbon"), icon="🌍"),
    st.Page("pages/load_model.py", title=t("load"), icon="🖥️"),
    st.Page("pages/scheduler_lab.py", title=t("scheduler"), icon="🎛️"),
    st.Page("pages/national.py", title=t("national"), icon="🇹🇷"),
    st.Page("pages/fleets.py", title=t("fleets"), icon="🏭"),
    st.Page("pages/energy.py", title=t("energy"), icon="🔌"),
    st.Page("pages/methods.py", title=t("methods"), icon="📚"),
]
st.navigation(pages).run()
