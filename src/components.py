"""Komponen antarmuka bersama: sidebar, hero banner, dan KPI card."""

import streamlit as st

from src.config import format_int, format_rp


def render_sidebar(
    df_clean,
    meta: dict,
    min_year: int,
    max_year: int,
    n_provinces: int,
    n_commodities: int,
) -> None:
    ordered_clusters = meta["ordered_clusters"]
    cluster_info = meta["cluster_info"]

    with st.sidebar:
        st.markdown("### 🌾 Tentang Aplikasi")
        st.write(
            "Dashboard analisis **CRISP-DM** berbasis algoritma **K-Means** dan reduksi dimensi "
            "**PCA 2D** untuk memetakan pola spasial dan temporal harga bahan pangan nasional."
        )

        st.divider()
        st.markdown("### 📌 Ringkasan Dataset")
        st.markdown(
            f"- **Observasi:** {format_int(len(df_clean))} baris\n"
            f"- **Cakupan:** {n_provinces} provinsi\n"
            f"- **Komoditas:** {n_commodities} bahan pokok\n"
            f"- **Periode:** {min_year}–{max_year}\n"
            f"- **Klaster:** {len(ordered_clusters)} kelompok"
        )

        st.divider()
        st.markdown("### 🎨 Legenda Profil Klaster")
        for cid in ordered_clusters:
            info = cluster_info[cid]
            st.markdown(
                f"""
                <div style="border-left: 4px solid {info['color']}; padding: 0.35rem 0 0.35rem 0.7rem; margin-bottom: 0.65rem;">
                    <div style="font-weight: 700; font-size: 0.86rem; color: #0F172A;">{info['label']}</div>
                    <div style="font-size: 0.79rem; color: #475569;">
                        {info['count']} provinsi · Rata-rata {format_rp(info['mean_price'])}/kg
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.caption("Dibangun dengan Streamlit, Pandas, Plotly, Scikit-learn, dan Joblib.")


def render_hero_and_kpis(
    df_clean,
    meta: dict,
    min_year: int,
    max_year: int,
    n_provinces: int,
    n_commodities: int,
) -> None:
    ordered_clusters = meta["ordered_clusters"]

    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>🌾 Pengelompokan Pola Harga Bahan Pangan Indonesia</h1>
            <p>
                Analisis spasial dan temporal harga bahan pokok nasional menggunakan metodologi
                CRISP-DM, algoritma K-Means Clustering, dan visualisasi PCA 2D.
            </p>
            <div class="hero-badges">
                <span class="hero-badge">{n_provinces} Provinsi</span>
                <span class="hero-badge">{n_commodities} Komoditas</span>
                <span class="hero-badge">{min_year}–{max_year}</span>
                <span class="hero-badge">K-Means Clustering</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Observasi", format_int(len(df_clean)))
    kpi2.metric("Cakupan Wilayah", f"{n_provinces} Provinsi")
    kpi3.metric("Komoditas Dianalisis", f"{n_commodities} Komoditas")
    kpi4.metric("Jumlah Klaster K-Means", f"{len(ordered_clusters)} Klaster")

    st.write("")
