from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# Konfigurasi Halaman & Gaya Visual
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Klasterisasi Harga Pangan Indonesia | K-Means",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    .hero-banner {
        background: linear-gradient(135deg, #0F766E 0%, #115E59 60%, #134E4A 100%);
        color: #FFFFFF;
        padding: 1.75rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 118, 110, 0.16);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.95rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        line-height: 1.25;
    }
    .hero-banner p {
        color: #CCFBF1;
        font-size: 0.98rem;
        margin: 0 0 1rem 0;
        max-width: 780px;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #F0FDFA;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.82rem;
        font-weight: 600;
        color: #475569;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
    }

    .cluster-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
    }
    .cluster-card-title {
        font-size: 0.95rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        color: #0F172A;
    }
    .cluster-card-meta {
        font-size: 0.82rem;
        color: #475569;
        margin-bottom: 0.45rem;
        font-weight: 600;
    }
    .cluster-card-desc {
        font-size: 0.84rem;
        color: #64748B;
        margin: 0;
        line-height: 1.45;
    }

    .prediction-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-top: 0.75rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
    }
    .prediction-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .prediction-title {
        font-size: 1.4rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
    }
    .prediction-desc {
        color: #334155;
        font-size: 0.92rem;
        margin: 0;
        line-height: 1.5;
    }

    .legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        align-items: center;
        margin: 0.25rem 0 0.75rem 0;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.84rem;
        color: #334155;
        font-weight: 500;
    }
    .legend-dot {
        width: 12px;
        height: 12px;
        border-radius: 3px;
        display: inline-block;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# Utilitas & Pemuatan Data / Model
# =============================================================================
def format_rp(value: float) -> str:
    return f"Rp {value:,.0f}".replace(",", ".")


def format_int(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%".replace(".", ",")


def pretty_feature_name(col: str) -> str:
    return col.replace("mean_", "").replace("_", " ").title()


@st.cache_data(show_spinner="Memuat dataset harga pangan...")
def load_data():
    df_clean = pd.read_csv(BASE_DIR / "data_harga_pangan_clean.csv")
    df_clean["observed_on"] = pd.to_datetime(df_clean["observed_on"])
    df_clean = df_clean.sort_values("observed_on").reset_index(drop=True)

    df_prov = pd.read_csv(BASE_DIR / "hasil_klaster_provinsi.csv")

    yearly_path = BASE_DIR / "hasil_klaster_prov_tahun.csv"
    df_yearly = pd.read_csv(yearly_path) if yearly_path.exists() else None
    return df_clean, df_prov, df_yearly


@st.cache_resource(show_spinner="Memuat model K-Means...")
def load_models():
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    kmeans = joblib.load(BASE_DIR / "kmeans_model.pkl")
    return scaler, kmeans


try:
    df_clean, df_prov, df_yearly = load_data()
    scaler, kmeans = load_models()
except Exception as exc:
    st.error(
        "Gagal memuat file dataset atau model. Pastikan semua file `.csv` dan `.pkl` "
        f"tersedia di folder yang sama dengan `app.py`.\n\nDetail error: `{exc}`"
    )
    st.stop()


# =============================================================================
# Pemetaan Profil Klaster Dinamis Berdasarkan Rata-rata Harga
# =============================================================================
TIER_TEMPLATES = [
    {
        "tier": "Harga Rendah / Stabil",
        "color": "#10B981",
        "bg": "#ECFDF5",
        "desc": "Wilayah sentra produksi dan distribusi relatif lancar dengan tingkat harga pangan paling terjangkau.",
    },
    {
        "tier": "Harga Menengah / Transisi",
        "color": "#F59E0B",
        "bg": "#FFFBEB",
        "desc": "Wilayah urban, kepulauan, dan Kalimantan dengan tekanan harga moderat hingga tinggi.",
    },
    {
        "tier": "Harga Tinggi / Logistik Timur",
        "color": "#EF4444",
        "bg": "#FEF2F2",
        "desc": "Wilayah Indonesia Timur dan perbatasan yang umumnya dipengaruhi tingginya biaya distribusi.",
    },
]

cluster_means = (
    df_prov.groupby("cluster")["overall_mean_price"].mean().sort_values()
)
ordered_clusters = [int(c) for c in cluster_means.index]

CLUSTER_INFO = {}
for rank, cid in enumerate(ordered_clusters):
    tpl = TIER_TEMPLATES[min(rank, len(TIER_TEMPLATES) - 1)]
    sub = df_prov[df_prov["cluster"] == cid]
    CLUSTER_INFO[cid] = {
        "cluster": cid,
        "tier": tpl["tier"],
        "label": f"Klaster {cid} — {tpl['tier']}",
        "color": tpl["color"],
        "bg": tpl["bg"],
        "desc": tpl["desc"],
        "count": int(len(sub)),
        "mean_price": float(sub["overall_mean_price"].mean()),
        "mean_cv": float(sub["avg_volatility_cv"].mean()),
        "rank": rank,
    }

CATEGORY_ORDER = [CLUSTER_INFO[c]["label"] for c in ordered_clusters]
COLOR_MAP = {CLUSTER_INFO[c]["label"]: CLUSTER_INFO[c]["color"] for c in ordered_clusters}

df_prov = df_prov.copy()
df_prov["cluster"] = df_prov["cluster"].astype(int)
df_prov["cluster_label"] = df_prov["cluster"].map(lambda c: CLUSTER_INFO[c]["label"])

if df_yearly is not None:
    df_yearly = df_yearly.copy()
    df_yearly["cluster"] = df_yearly["cluster"].astype(int)
    df_yearly["cluster_label"] = df_yearly["cluster"].map(lambda c: CLUSTER_INFO[c]["label"])

if hasattr(scaler, "feature_names_in_"):
    EXPECTED_FEATURES = list(scaler.feature_names_in_)
else:
    EXPECTED_FEATURES = [c for c in df_prov.columns if c.startswith("mean_")] + ["avg_volatility_cv"]

PRICE_FEATURES = [c for c in EXPECTED_FEATURES if c.startswith("mean_")]

min_year = int(df_clean["year"].min())
max_year = int(df_clean["year"].max())
n_provinces = int(df_prov["province_name"].nunique())
n_commodities = int(df_clean["commodity_label"].nunique())


# =============================================================================
# Sidebar Informatif
# =============================================================================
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
        info = CLUSTER_INFO[cid]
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


# =============================================================================
# Hero Header & Baris KPI Utama
# =============================================================================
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


# =============================================================================
# Navigasi Tab Utama
# =============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Dashboard EDA Interaktif",
        "🧩 Hasil Klaster K-Means",
        "📅 Evolusi Klaster Tahunan",
        "🔮 Simulasi Prediksi Spasial",
    ]
)


# -----------------------------------------------------------------------------
# TAB 1: Dashboard EDA Interaktif
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("📊 Eksplorasi Tren Harga Bahan Pangan")
    st.caption("Pilih komoditas, provinsi, dan rentang tahun untuk membandingkan dinamika harga secara interaktif.")

    commodities = sorted(df_clean["commodity_label"].unique().tolist())
    provinces = sorted(df_clean["province_name"].unique().tolist())
    preferred_defaults = [p for p in ["DKI Jakarta", "Jawa Timur", "Papua"] if p in provinces]
    default_provinces = preferred_defaults if preferred_defaults else provinces[:3]

    fcol1, fcol2, fcol3 = st.columns([1.1, 1.8, 1.1])
    with fcol1:
        selected_commodity = st.selectbox("Pilih Komoditas", commodities)
    with fcol2:
        selected_provinces = st.multiselect(
            "Pilih Provinsi (Grafik Tren)",
            provinces,
            default=default_provinces,
        )
    with fcol3:
        year_range = st.slider(
            "Rentang Tahun",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year),
            step=1,
        )

    df_scope = df_clean[
        (df_clean["commodity_label"] == selected_commodity)
        & (df_clean["year"] >= year_range[0])
        & (df_clean["year"] <= year_range[1])
    ]
    df_trend = df_scope[df_scope["province_name"].isin(selected_provinces)]

    if df_trend.empty:
        st.warning("Silakan pilih minimal satu provinsi yang memiliki data pada rentang tahun tersebut.")
    else:
        avg_val = float(df_trend["price_idr_per_kg"].mean())
        max_row = df_trend.loc[df_trend["price_idr_per_kg"].idxmax()]
        min_row = df_trend.loc[df_trend["price_idr_per_kg"].idxmin()]

        m1, m2, m3 = st.columns(3)
        m1.metric("Rata-rata Harga (Pilihan)", f"{format_rp(avg_val)}/kg")
        m2.metric(
            "Harga Tertinggi",
            f"{format_rp(float(max_row['price_idr_per_kg']))}/kg",
            f"{max_row['province_name']} ({int(max_row['year'])})",
            delta_color="off",
        )
        m3.metric(
            "Harga Terendah",
            f"{format_rp(float(min_row['price_idr_per_kg']))}/kg",
            f"{min_row['province_name']} ({int(min_row['year'])})",
            delta_color="off",
        )

        fig_line = px.line(
            df_trend.sort_values("observed_on"),
            x="observed_on",
            y="price_idr_per_kg",
            color="province_name",
            title=f"Tren Harga {selected_commodity} ({year_range[0]}–{year_range[1]})",
            labels={
                "observed_on": "Tanggal Observasi",
                "price_idr_per_kg": "Harga (Rp/kg)",
                "province_name": "Provinsi",
            },
            template="plotly_white",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_line.update_layout(
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
            yaxis=dict(tickprefix="Rp ", tickformat=",.0f", gridcolor="#E2E8F0"),
            xaxis=dict(gridcolor="#F1F5F9"),
            margin=dict(l=10, r=10, t=65, b=10),
            height=420,
        )
        st.plotly_chart(fig_line, use_container_width=True)

    if not df_scope.empty:
        st.markdown(f"#### Perbandingan Nasional — {selected_commodity} ({year_range[0]}–{year_range[1]})")
        bcol1, bcol2 = st.columns(2)

        with bcol1:
            region_avg = (
                df_scope.groupby("region", as_index=False)["price_idr_per_kg"]
                .mean()
                .sort_values("price_idr_per_kg", ascending=True)
            )
            region_avg["price_label"] = region_avg["price_idr_per_kg"].map(format_rp)
            fig_region = px.bar(
                region_avg,
                x="price_idr_per_kg",
                y="region",
                orientation="h",
                title="Rata-rata Harga per Wilayah (Region)",
                labels={"price_idr_per_kg": "Rata-rata Harga (Rp/kg)", "region": "Wilayah"},
                template="plotly_white",
                color_discrete_sequence=["#0F766E"],
                text="price_label",
            )
            fig_region.update_traces(textposition="outside", cliponaxis=False)
            fig_region.update_layout(
                xaxis=dict(tickprefix="Rp ", tickformat=",.0f", gridcolor="#E2E8F0"),
                margin=dict(l=10, r=60, t=50, b=10),
                height=380,
            )
            st.plotly_chart(fig_region, use_container_width=True)

        with bcol2:
            prov_avg = (
                df_scope.groupby(["province_name", "region"], as_index=False)["price_idr_per_kg"]
                .mean()
            )
            top5_high = prov_avg.nlargest(5, "price_idr_per_kg").assign(kategori="Top 5 Termahal")
            top5_low = prov_avg.nsmallest(5, "price_idr_per_kg").assign(kategori="Top 5 Termurah")
            top_compare = pd.concat([top5_low, top5_high], ignore_index=True).sort_values(
                "price_idr_per_kg", ascending=True
            )
            top_compare["price_label"] = top_compare["price_idr_per_kg"].map(format_rp)
            fig_top = px.bar(
                top_compare,
                x="price_idr_per_kg",
                y="province_name",
                color="kategori",
                orientation="h",
                title="Top 5 Provinsi Termahal vs Termurah",
                labels={
                    "price_idr_per_kg": "Rata-rata Harga (Rp/kg)",
                    "province_name": "Provinsi",
                    "kategori": "",
                },
                color_discrete_map={
                    "Top 5 Termahal": "#EF4444",
                    "Top 5 Termurah": "#10B981",
                },
                template="plotly_white",
                text="price_label",
                hover_data={"region": True},
            )
            fig_top.update_traces(textposition="outside", cliponaxis=False)
            fig_top.update_layout(
                xaxis=dict(tickprefix="Rp ", tickformat=",.0f", gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=10, r=60, t=65, b=10),
                height=380,
            )
            st.plotly_chart(fig_top, use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 2: Hasil Klaster K-Means
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("🧩 Hasil & Profil Klaster Spasial K-Means")
    st.caption(
        "Pengelompokan 34 provinsi berdasarkan rata-rata harga 10 komoditas dan volatilitas harga (CV)."
    )

    card_cols = st.columns(len(ordered_clusters))
    for col, cid in zip(card_cols, ordered_clusters):
        info = CLUSTER_INFO[cid]
        with col:
            st.markdown(
                f"""
                <div class="cluster-card" style="border-top: 4px solid {info['color']};">
                    <div class="cluster-card-title">{info['label']}</div>
                    <div class="cluster-card-meta">
                        {info['count']} provinsi · Rata-rata {format_rp(info['mean_price'])}/kg · CV {format_pct(info['mean_cv'])}
                    </div>
                    <p class="cluster-card-desc">{info['desc']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    pcol1, pcol2 = st.columns([1.3, 1.0])

    with pcol1:
        show_labels = st.checkbox("Tampilkan label nama provinsi pada scatter plot", value=False)
        scatter_kwargs = dict(
            data_frame=df_prov,
            x="pca_1",
            y="pca_2",
            color="cluster_label",
            color_discrete_map=COLOR_MAP,
            category_orders={"cluster_label": CATEGORY_ORDER},
            hover_name="province_name",
            hover_data={
                "region": True,
                "overall_mean_price": ":,.0f",
                "avg_volatility_cv": ":.2%",
                "pca_1": ":.2f",
                "pca_2": ":.2f",
                "cluster_label": True,
            },
            labels={
                "pca_1": "Komponen Utama 1 (PCA 1)",
                "pca_2": "Komponen Utama 2 (PCA 2)",
                "cluster_label": "Klaster",
                "region": "Wilayah",
                "overall_mean_price": "Rata-rata Harga (Rp)",
                "avg_volatility_cv": "Volatilitas (CV)",
            },
            title="Visualisasi Klaster PCA 2D",
            template="plotly_white",
        )
        if show_labels:
            scatter_kwargs["text"] = "province_name"

        fig_pca = px.scatter(**scatter_kwargs)
        fig_pca.update_traces(
            marker=dict(size=12, line=dict(width=1.2, color="#FFFFFF")),
            textposition="top center",
            textfont=dict(size=10, color="#334155"),
        )
        fig_pca.update_layout(
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, title_text=""),
            xaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
            yaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
            margin=dict(l=10, r=10, t=50, b=60),
            height=460,
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with pcol2:
        st.markdown("#### Anggota Provinsi per Klaster")
        filter_options = ["Semua Klaster"] + CATEGORY_ORDER
        selected_cluster_label = st.selectbox("Filter Klaster", filter_options)

        members = df_prov.copy()
        if selected_cluster_label != "Semua Klaster":
            members = members[members["cluster_label"] == selected_cluster_label]

        members = (
            members[["province_name", "region", "cluster", "overall_mean_price", "avg_volatility_cv"]]
            .sort_values("overall_mean_price", ascending=False)
            .rename(
                columns={
                    "province_name": "Provinsi",
                    "region": "Wilayah",
                    "cluster": "Klaster",
                    "overall_mean_price": "Rata-rata Harga",
                    "avg_volatility_cv": "Volatilitas (CV)",
                }
            )
        )
        styled_members = members.style.format(
            {
                "Rata-rata Harga": lambda v: format_rp(v),
                "Volatilitas (CV)": lambda v: format_pct(v),
            }
        )
        st.dataframe(styled_members, hide_index=True, use_container_width=True, height=390)

    st.divider()
    st.markdown("#### Perbandingan Rata-rata Harga 10 Komoditas per Klaster")
    profile_df = (
        df_prov.groupby("cluster_label", as_index=False)[PRICE_FEATURES]
        .mean()
        .melt(id_vars="cluster_label", var_name="komoditas", value_name="rata_harga")
    )
    profile_df["komoditas"] = profile_df["komoditas"].map(pretty_feature_name)

    fig_profile = px.bar(
        profile_df,
        x="komoditas",
        y="rata_harga",
        color="cluster_label",
        barmode="group",
        color_discrete_map=COLOR_MAP,
        category_orders={"cluster_label": CATEGORY_ORDER},
        labels={
            "komoditas": "Komoditas",
            "rata_harga": "Rata-rata Harga (Rp/kg)",
            "cluster_label": "Klaster",
        },
        template="plotly_white",
    )
    fig_profile.update_layout(
        yaxis=dict(tickprefix="Rp ", tickformat=",.0f", gridcolor="#E2E8F0"),
        xaxis=dict(tickangle=-20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        margin=dict(l=10, r=10, t=40, b=10),
        height=400,
    )
    st.plotly_chart(fig_profile, use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 3: Evolusi Klaster Tahunan
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("📅 Evolusi Klaster Provinsi per Tahun")
    if df_yearly is None:
        st.info("File `hasil_klaster_prov_tahun.csv` tidak ditemukan sehingga tab evolusi tahunan tidak dapat ditampilkan.")
    else:
        st.caption(
            "Pantau bagaimana posisi klaster harga pangan tiap provinsi berubah dari tahun ke tahun."
        )

        regions = ["Semua Wilayah"] + sorted(df_yearly["region"].unique().tolist())
        selected_region = st.selectbox("Filter Wilayah (Region)", regions)

        df_y = df_yearly.copy()
        if selected_region != "Semua Wilayah":
            df_y = df_y[df_y["region"] == selected_region]

        # Mapping cluster id ke peringkat harga (0 = terendah, 1 = menengah, 2 = tertinggi)
        rank_map = {cid: CLUSTER_INFO[cid]["rank"] for cid in ordered_clusters}
        df_y["rank"] = df_y["cluster"].map(rank_map)

        # Urutkan provinsi berdasarkan rata-rata harga keseluruhan agar gradasi rapi
        prov_order = (
            df_y.groupby("province_name")["overall_mean_price"]
            .mean()
            .sort_values(ascending=True)
            .index.tolist()
        )
        years_sorted = sorted(df_y["year"].unique().tolist())

        pivot_rank = df_y.pivot_table(index="province_name", columns="year", values="rank", aggfunc="first")
        pivot_rank = pivot_rank.reindex(index=prov_order, columns=years_sorted)

        pivot_price = df_y.pivot_table(
            index="province_name", columns="year", values="overall_mean_price", aggfunc="first"
        ).reindex(index=prov_order, columns=years_sorted)

        pivot_label = df_y.pivot_table(
            index="province_name", columns="year", values="cluster_label", aggfunc="first"
        ).reindex(index=prov_order, columns=years_sorted)

        hover_text = []
        for prov in prov_order:
            row_txt = []
            for yr in years_sorted:
                lbl = pivot_label.loc[prov, yr]
                prc = pivot_price.loc[prov, yr]
                if pd.notna(lbl) and pd.notna(prc):
                    row_txt.append(f"<b>{prov} ({yr})</b><br>{lbl}<br>Rata-rata: {format_rp(float(prc))}/kg")
                else:
                    row_txt.append(f"<b>{prov} ({yr})</b><br>Tidak ada data")
            hover_text.append(row_txt)

        # Discrete colorscale untuk 3 tingkat harga
        n_cls = len(ordered_clusters)
        discrete_colors = [CLUSTER_INFO[c]["color"] for c in ordered_clusters]
        colorscale = []
        for idx, clr in enumerate(discrete_colors):
            lo = idx / n_cls
            hi = (idx + 1) / n_cls
            colorscale.append([lo, clr])
            colorscale.append([hi, clr])

        legend_html = "".join(
            f'<span class="legend-item"><span class="legend-dot" style="background:{CLUSTER_INFO[c]["color"]};"></span>'
            f'{CLUSTER_INFO[c]["label"]}</span>'
            for c in ordered_clusters
        )
        st.markdown(f'<div class="legend-row">{legend_html}</div>', unsafe_allow_html=True)

        fig_heat = go.Figure(
            data=go.Heatmap(
                z=pivot_rank.values,
                x=[str(y) for y in years_sorted],
                y=prov_order,
                text=hover_text,
                hoverinfo="text",
                colorscale=colorscale,
                zmin=-0.5,
                zmax=n_cls - 0.5,
                showscale=False,
                xgap=3,
                ygap=3,
            )
        )
        heatmap_height = max(320, min(900, 120 + len(prov_order) * 22))
        fig_heat.update_layout(
            title="Matriks Pergeseran Klaster Provinsi per Tahun",
            xaxis=dict(title="Tahun", side="top"),
            yaxis=dict(title="", automargin=True),
            template="plotly_white",
            margin=dict(l=10, r=10, t=70, b=20),
            height=heatmap_height,
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        st.markdown("#### Distribusi Jumlah Provinsi per Klaster tiap Tahun")
        counts_yr = (
            df_y.groupby(["year", "cluster_label"], as_index=False)["province_name"]
            .nunique()
            .rename(columns={"province_name": "jumlah_provinsi"})
        )
        counts_yr["year_str"] = counts_yr["year"].astype(str)

        fig_stack = px.bar(
            counts_yr,
            x="year_str",
            y="jumlah_provinsi",
            color="cluster_label",
            color_discrete_map=COLOR_MAP,
            category_orders={"cluster_label": CATEGORY_ORDER},
            barmode="stack",
            labels={
                "year_str": "Tahun",
                "jumlah_provinsi": "Jumlah Provinsi",
                "cluster_label": "Klaster",
            },
            template="plotly_white",
            text="jumlah_provinsi",
        )
        fig_stack.update_traces(textposition="inside")
        fig_stack.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
            yaxis=dict(gridcolor="#E2E8F0"),
            margin=dict(l=10, r=10, t=40, b=10),
            height=340,
        )
        st.plotly_chart(fig_stack, use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 4: Simulasi Prediksi Spasial
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("🔮 Simulasi Prediksi Klaster Spasial Baru")
    st.write(
        "Masukkan estimasi rata-rata harga pangan (Rp/kg) dan tingkat volatilitas (CV) "
        "untuk memprediksi wilayah simulasi masuk ke klaster mana."
    )

    def set_preset_values(values_dict: dict):
        for col_name in PRICE_FEATURES:
            st.session_state[f"sim_{col_name}"] = int(round(float(values_dict[col_name]) / 500.0) * 500)
        st.session_state["sim_avg_volatility_cv"] = round(float(values_dict["avg_volatility_cv"]), 2)

    def apply_national_preset():
        means_dict = {col_name: float(df_prov[col_name].mean()) for col_name in EXPECTED_FEATURES}
        set_preset_values(means_dict)

    def apply_province_preset(prov_name: str):
        row = df_prov[df_prov["province_name"] == prov_name]
        if not row.empty:
            set_preset_values(row.iloc[0][EXPECTED_FEATURES].to_dict())

    # Inisialisasi default state satu kali sebelum widget dirender
    for col_name in PRICE_FEATURES:
        sk = f"sim_{col_name}"
        if sk not in st.session_state:
            st.session_state[sk] = int(round(float(df_prov[col_name].mean()) / 500.0) * 500)
    if "sim_avg_volatility_cv" not in st.session_state:
        st.session_state["sim_avg_volatility_cv"] = round(float(df_prov["avg_volatility_cv"].mean()), 2)

    st.markdown("**Preset Cepat:**")
    pc1, pc2, pc3, pc4 = st.columns(4)
    pc1.button("🌐 Rata-rata Nasional", on_click=apply_national_preset, use_container_width=True)
    if "Jawa Timur" in df_prov["province_name"].values:
        pc2.button(
            "🟢 Contoh: Jawa Timur",
            on_click=apply_province_preset,
            args=("Jawa Timur",),
            use_container_width=True,
        )
    if "DKI Jakarta" in df_prov["province_name"].values:
        pc3.button(
            "🟡 Contoh: DKI Jakarta",
            on_click=apply_province_preset,
            args=("DKI Jakarta",),
            use_container_width=True,
        )
    if "Papua" in df_prov["province_name"].values:
        pc4.button(
            "🔴 Contoh: Papua",
            on_click=apply_province_preset,
            args=("Papua",),
            use_container_width=True,
        )

    st.write("")
    in_col_a, in_col_b = st.columns(2)
    for idx, feat in enumerate(PRICE_FEATURES):
        target_col = in_col_a if idx % 2 == 0 else in_col_b
        target_col.number_input(
            f"Rata-rata Harga {pretty_feature_name(feat)} (Rp/kg)",
            min_value=0,
            step=500,
            key=f"sim_{feat}",
        )

    st.slider(
        "Estimasi Nilai Volatilitas Harga (CV)",
        min_value=0.0,
        max_value=1.0,
        step=0.01,
        key="sim_avg_volatility_cv",
        help="Koefisien Variasi (rasio simpangan baku terhadap rata-rata harga). Contoh: 0.18 = 18%.",
    )

    if st.button("🔮 Prediksi Klaster", type="primary", use_container_width=True):
        input_values = [st.session_state[f"sim_{col}"] for col in EXPECTED_FEATURES]
        input_df = pd.DataFrame([input_values], columns=EXPECTED_FEATURES)

        scaled_input = scaler.transform(input_df)
        pred_cluster = int(kmeans.predict(scaled_input)[0])
        pred_info = CLUSTER_INFO[pred_cluster]
        sim_mean_price = float(np.mean([st.session_state[f"sim_{c}"] for c in PRICE_FEATURES]))

        st.markdown(
            f"""
            <div class="prediction-card" style="border-left: 6px solid {pred_info['color']}; background-color: {pred_info['bg']};">
                <div class="prediction-label">Hasil Prediksi Model K-Means</div>
                <div class="prediction-title" style="color: {pred_info['color']};">
                    {pred_info['label']}
                </div>
                <p class="prediction-desc">
                    {pred_info['desc']}<br>
                    <strong>Rata-rata harga 10 komoditas simulasi:</strong> {format_rp(sim_mean_price)}/kg ·
                    <strong>Volatilitas (CV):</strong> {format_pct(float(st.session_state['sim_avg_volatility_cv']))}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Cari 3 provinsi paling mirip di ruang fitur ter-standardisasi
        scaled_provs = scaler.transform(df_prov[EXPECTED_FEATURES])
        distances = np.linalg.norm(scaled_provs - scaled_input[0], axis=1)
        nearest_df = df_prov.copy()
        nearest_df["jarak"] = distances
        top3 = (
            nearest_df.nsmallest(3, "jarak")[
                ["province_name", "region", "cluster_label", "overall_mean_price", "jarak"]
            ]
            .rename(
                columns={
                    "province_name": "Provinsi",
                    "region": "Wilayah",
                    "cluster_label": "Klaster",
                    "overall_mean_price": "Rata-rata Harga",
                    "jarak": "Jarak Fitur (Euclidean)",
                }
            )
        )
        styled_top3 = top3.style.format(
            {
                "Rata-rata Harga": lambda v: format_rp(v),
                "Jarak Fitur (Euclidean)": "{:.3f}",
            }
        )
        st.markdown("#### 3 Provinsi Paling Mirip dengan Simulasi Anda")
        st.dataframe(styled_top3, hide_index=True, use_container_width=True)
