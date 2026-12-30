"""Tab 3: Evolusi Klaster Provinsi per Tahun."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import format_rp


def render_evolution_tab(meta: dict) -> None:
    df_yearly = meta["df_yearly"]
    ordered_clusters = meta["ordered_clusters"]
    cluster_info = meta["cluster_info"]
    category_order = meta["category_order"]
    color_map = meta["color_map"]

    st.subheader("📅 Evolusi Klaster Provinsi per Tahun")
    if df_yearly is None:
        st.info(
            "File `data/hasil_klaster_prov_tahun.csv` tidak ditemukan sehingga tab evolusi tahunan tidak dapat ditampilkan."
        )
        return

    st.caption("Pantau bagaimana posisi klaster harga pangan tiap provinsi berubah dari tahun ke tahun.")

    regions = ["Semua Wilayah"] + sorted(df_yearly["region"].unique().tolist())
    selected_region = st.selectbox("Filter Wilayah (Region)", regions)

    df_y = df_yearly.copy()
    if selected_region != "Semua Wilayah":
        df_y = df_y[df_y["region"] == selected_region]

    rank_map = {cid: cluster_info[cid]["rank"] for cid in ordered_clusters}
    df_y["rank"] = df_y["cluster"].map(rank_map)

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

    n_cls = len(ordered_clusters)
    discrete_colors = [cluster_info[c]["color"] for c in ordered_clusters]
    colorscale = []
    for idx, clr in enumerate(discrete_colors):
        lo = idx / n_cls
        hi = (idx + 1) / n_cls
        colorscale.append([lo, clr])
        colorscale.append([hi, clr])

    legend_html = "".join(
        f'<span class="legend-item"><span class="legend-dot" style="background:{cluster_info[c]["color"]};"></span>'
        f'{cluster_info[c]["label"]}</span>'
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
        separators=",.",
        xaxis=dict(title="Tahun", side="top"),
        yaxis=dict(title="", automargin=True),
        template="plotly_white",
        margin=dict(l=10, r=10, t=70, b=20),
        height=heatmap_height,
    )
    st.plotly_chart(fig_heat, width="stretch")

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
        color_discrete_map=color_map,
        category_orders={"cluster_label": category_order},
        barmode="stack",
        labels={
            "year_str": "Tahun",
            "jumlah_provinsi": "Jumlah Provinsi",
            "cluster_label": "Klaster",
        },
        template="plotly_white",
        text="jumlah_provinsi",
    )
    fig_stack.update_traces(
        textposition="inside",
        textangle=0,
        insidetextanchor="middle",
        textfont=dict(size=11),
    )
    fig_stack.update_layout(
        separators=",.",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        yaxis=dict(gridcolor="#E2E8F0"),
        margin=dict(l=10, r=10, t=40, b=10),
        height=340,
    )
    st.plotly_chart(fig_stack, width="stretch")
