"""Tab 1: Dashboard EDA Interaktif."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import format_rp


def render_eda_tab(df_clean: pd.DataFrame, min_year: int, max_year: int) -> None:
    st.subheader("📊 Eksplorasi Tren Harga Bahan Pangan")
    st.caption(
        "Pilih komoditas, provinsi, dan rentang tahun untuk membandingkan dinamika harga secara interaktif."
    )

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
        m1.metric(
            "Rata-rata Harga (Pilihan)",
            f"{format_rp(avg_val)}/kg",
            "Sesuai filter aktif",
            delta_color="off",
        )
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
            separators=",.",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
            yaxis=dict(tickprefix="Rp ", tickformat=",.0f", gridcolor="#E2E8F0"),
            xaxis=dict(gridcolor="#F1F5F9"),
            margin=dict(l=10, r=10, t=65, b=10),
            height=420,
        )
        st.plotly_chart(fig_line, width="stretch")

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
                title="Rata-rata Harga per Wilayah",
                labels={"price_idr_per_kg": "Rata-rata Harga (Rp/kg)", "region": "Wilayah"},
                template="plotly_white",
                color_discrete_sequence=["#0F766E"],
                text="price_label",
            )
            fig_region.update_traces(textposition="outside", cliponaxis=False)
            fig_region.update_layout(
                separators=",.",
                xaxis=dict(tickprefix="Rp ", tickformat=",.0f", gridcolor="#E2E8F0"),
                margin=dict(l=10, r=70, t=55, b=60),
                height=410,
            )
            st.plotly_chart(fig_region, width="stretch")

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
                separators=",.",
                xaxis=dict(tickprefix="Rp ", tickformat=",.0f", gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, title_text=""),
                margin=dict(l=10, r=70, t=55, b=60),
                height=410,
            )
            st.plotly_chart(fig_top, width="stretch")
