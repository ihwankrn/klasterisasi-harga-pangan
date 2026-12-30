"""Entry point aplikasi Streamlit Klasterisasi Harga Pangan Indonesia."""

import streamlit as st

from src.components import render_hero_and_kpis, render_sidebar
from src.config import PAGE_CONFIG, inject_css
from src.data_loader import build_cluster_metadata, load_data, load_models
from src.tabs import (
    render_clustering_tab,
    render_eda_tab,
    render_evolution_tab,
    render_prediction_tab,
)

# =============================================================================
# Konfigurasi Halaman & Styling
# =============================================================================
st.set_page_config(**PAGE_CONFIG)
inject_css()


# =============================================================================
# Pemuatan Dataset & Model
# =============================================================================
try:
    df_clean, df_prov_raw, df_yearly_raw = load_data()
    scaler, kmeans = load_models()
except Exception as exc:
    st.error(
        "Gagal memuat file dataset atau model. Pastikan file `.csv` tersedia di folder "
        "`data/` dan file `.pkl` tersedia di folder `models/`.\n\n"
        f"Detail error: `{exc}`"
    )
    st.stop()

meta = build_cluster_metadata(df_prov_raw, df_yearly_raw, scaler, kmeans)

min_year = int(df_clean["year"].min())
max_year = int(df_clean["year"].max())
n_provinces = int(meta["df_prov"]["province_name"].nunique())
n_commodities = int(df_clean["commodity_label"].nunique())


# =============================================================================
# Sidebar, Header, KPI & Tab Navigasi
# =============================================================================
render_sidebar(df_clean, meta, min_year, max_year, n_provinces, n_commodities)
render_hero_and_kpis(df_clean, meta, min_year, max_year, n_provinces, n_commodities)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Dashboard EDA Interaktif",
        "🧩 Hasil Klaster K-Means",
        "📅 Evolusi Klaster Tahunan",
        "🔮 Simulasi Prediksi Spasial",
    ]
)

with tab1:
    render_eda_tab(df_clean, min_year, max_year)

with tab2:
    render_clustering_tab(meta)

with tab3:
    render_evolution_tab(meta)

with tab4:
    render_prediction_tab(meta, scaler, kmeans)
