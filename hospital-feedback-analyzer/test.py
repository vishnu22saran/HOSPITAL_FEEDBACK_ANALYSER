"""Streamlit entry point for the upgraded Hospital Feedback Analyser.

Run with:
    streamlit run test.py
"""

import importlib
import sys

import dashboard

if not hasattr(dashboard, "main"):
    sys.modules.pop("dashboard", None)
    dashboard = importlib.import_module("dashboard")

dashboard.main()
