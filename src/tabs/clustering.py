"""Tab 2: Hasil & Profil Klaster Spasial K-Means."""

import plotly.express as px
import streamlit as st

from src.config import format_pct, format_rp, pretty_feature_name


def render_clustering_tab(meta: dict) -> None:
    df_prov = meta["df_prov"]
    ordered_clusters = meta["ordered_clusters"]
    cluster_info = meta["cluster_info"]
    category_order = meta["category_order"]
    color_map = meta["color_map"]
    price_features = meta["price_features"]

    st.subheader("🧩 Hasil & Profil Klaster Spasial K-Means")
    st.caption(
        "Pengelompokan 34 provinsi berdasarkan rata-rata harga 10 komoditas dan volatilitas harga (CV)."
    )

    card_cols = st.columns(len(ordered_clusters))
    for col, cid in zip(card_cols, ordered_clusters):
        info = cluster_info[cid]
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
    pcol1, pcol2 = st.columns([1.05, 1.15])

    with pcol1:
        show_labels = st.checkbox("Tampilkan label nama provinsi pada scatter plot", value=False)
        scatter_kwargs = dict(
            data_frame=df_prov,
            x="pca_1",
            y="pca_2",
            color="cluster_label",
            color_discrete_map=color_map,
            category_orders={"cluster_label": category_order},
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
            separators=",.",
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, title_text=""),
            xaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
            yaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
            margin=dict(l=10, r=10, t=50, b=60),
            height=460,
        )
        st.plotly_chart(fig_pca, width="stretch")

    with pcol2:
        st.markdown("#### Anggota Provinsi per Klaster")
        filter_options = ["Semua Klaster"] + category_order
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
        st.dataframe(styled_members, hide_index=True, width="stretch", height=390)

    st.divider()
    st.markdown("#### Perbandingan Rata-rata Harga 10 Komoditas per Klaster")
    profile_df = (
        df_prov.groupby("cluster_label", as_index=False)[price_features]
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
        color_discrete_map=color_map,
        category_orders={"cluster_label": category_order},
        labels={
            "komoditas": "Komoditas",
            "rata_harga": "Rata-rata Harga (Rp/kg)",
            "cluster_label": "Klaster",
        },
        template="plotly_white",
    )
    fig_profile.update_layout(
        separators=",.",
        yaxis=dict(tickprefix="Rp ", tickformat=",.0f", gridcolor="#E2E8F0"),
        xaxis=dict(tickangle=-20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        margin=dict(l=10, r=10, t=40, b=10),
        height=400,
    )
    st.plotly_chart(fig_profile, width="stretch")
