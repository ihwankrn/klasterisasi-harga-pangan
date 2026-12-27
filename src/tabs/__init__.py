"""Paket modul setiap tab pada dashboard Streamlit."""

from src.tabs.clustering import render_clustering_tab
from src.tabs.eda import render_eda_tab
from src.tabs.evolution import render_evolution_tab
from src.tabs.prediction import render_prediction_tab

__all__ = [
    "render_eda_tab",
    "render_clustering_tab",
    "render_evolution_tab",
    "render_prediction_tab",
]
