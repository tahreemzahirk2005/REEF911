"""REEF911 — An Intelligence System for Coral Reef Survival.

Launch with:  streamlit run app.py   (after executing REEF911.ipynb once)

This file only routes between the five pages in views/. Visual components live in
reefui/, and every number shown comes from the notebook's saved artifacts.
"""
import streamlit as st

from reefui import theme
from reefui.components import PAGES, navbar

st.set_page_config(page_title="REEF911 — Coral Reef Intelligence", page_icon=":material/waves:",
                   layout="wide", initial_sidebar_state="collapsed")

pages = [st.Page(path, title=name, url_path=path.split("/")[1][:-3], default=(i == 0))
         for i, (path, _, name) in enumerate(PAGES)]
current = st.navigation(pages, position="hidden")
theme.inject()
navbar(next(path for path, _, name in PAGES if name == current.title))
current.run()
theme.footer()
