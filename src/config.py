"""Konfigurasi path, tema, template profil klaster, dan helper format."""

from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

CLEAN_DATA_PATH = DATA_DIR / "data_harga_pangan_clean.csv"
PROVINCE_CLUSTER_PATH = DATA_DIR / "hasil_klaster_provinsi.csv"
YEARLY_CLUSTER_PATH = DATA_DIR / "hasil_klaster_prov_tahun.csv"

SCALER_PATH = MODELS_DIR / "scaler.pkl"
KMEANS_PATH = MODELS_DIR / "kmeans_model.pkl"

STYLE_CSS_PATH = ASSETS_DIR / "style.css"

PAGE_CONFIG = {
    "page_title": "Klasterisasi Harga Pangan Indonesia | K-Means",
    "page_icon": "🌾",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

TIER_TEMPLATES = [
    {
        "tier": "Harga Rendah / Stabil",
        "color": "#10B981",
        "bg": "#ECFDF5",
        "desc": "Wilayah sentra produksi dan distribusi relatif lancar dengan tingkat harga pangan paling terjangkau.",
        "recommendation": "Pertahankan kelancaran distribusi dan lakukan stabilisasi pasokan musiman menjelang hari besar karena volatilitas relatif lebih dinamis.",
    },
    {
        "tier": "Harga Menengah / Transisi",
        "color": "#F59E0B",
        "bg": "#FFFBEB",
        "desc": "Wilayah urban, kepulauan, dan Kalimantan dengan tekanan harga moderat hingga tinggi.",
        "recommendation": "Pantau komoditas sensitif (cabai, bawang, dan protein) serta optimalkan efisiensi rantai pasok antarwilayah agar harga tidak bergeser ke klaster tinggi.",
    },
    {
        "tier": "Harga Tinggi / Logistik Timur",
        "color": "#EF4444",
        "bg": "#FEF2F2",
        "desc": "Wilayah Indonesia Timur dan perbatasan yang umumnya dipengaruhi tingginya biaya distribusi.",
        "recommendation": "Prioritaskan efisiensi distribusi/logistik (subsidi angkut & tol laut), penguatan cadangan pangan daerah, dan operasi pasar terarah.",
    },
]


def format_rp(value: float) -> str:
    return f"Rp {value:,.0f}".replace(",", ".")


def format_int(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%".replace(".", ",")


def format_pct_1(ratio: float) -> str:
    return f"{ratio * 100:.1f}%".replace(".", ",")


def format_num(value: float, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def pretty_feature_name(col: str) -> str:
    return col.replace("mean_", "").replace("_", " ").title()


def inject_css() -> None:
    if STYLE_CSS_PATH.exists():
        css = STYLE_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
