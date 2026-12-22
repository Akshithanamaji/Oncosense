"""OncoSense -- application entrypoint and page router.

This file is the Streamlit entrypoint (`streamlit run app.py`). It registers
every page with `st.navigation` so that each page has a real URL and -- most
importantly -- a browser refresh on /Screening, /Patient_Dashboard, /History,
etc. reloads *that* page instead of falling back to the landing page.

The landing page markup itself lives in home.py; the rest of the screens live
in pages/. Navigation UI is hidden here (`position="hidden"`) because the app
ships its own landing-page navbar, mobile drawer, and per-page sidebars.

Run with:
    .venv\\Scripts\\python.exe -m streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from oncosense_common import install_page_router

_LOGO = Path(__file__).resolve().parent / "assets" / "logo.png"

st.set_page_config(
    page_title="OncoSense",
    page_icon=str(_LOGO) if _LOGO.exists() else "\U0001FA7B",
    layout="wide",
)

# Restore the page named in the address bar when Streamlit starts at the
# default page (it treats the entry URL path as the app root), so refreshing
# /Screening, /History, /Patient_Dashboard, ... keeps the user on that page.
install_page_router()

PAGES = [
    st.Page("home.py", title="Home", default=True),
    st.Page("pages/Screening.py", title="Doctor Screening", url_path="Screening"),
    st.Page("pages/Patient_Login.py", title="Patient Login", url_path="Patient_Login"),
    st.Page(
        "pages/Patient_Dashboard.py",
        title="Patient Dashboard",
        url_path="Patient_Dashboard",
    ),
    st.Page("pages/History.py", title="Patient History", url_path="History"),
    st.Page("pages/Appointments.py", title="Appointments", url_path="Appointments"),
    st.Page("pages/Education.py", title="Education Center", url_path="Education"),
    st.Page("pages/Research.py", title="Research", url_path="Research"),
    st.Page("pages/AI_Assistant.py", title="AI Assistant", url_path="AI_Assistant"),
]

_navigation = st.navigation(PAGES, position="hidden")
_navigation.run()
