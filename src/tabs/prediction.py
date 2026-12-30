"""Tab 4: Simulasi Prediksi Klaster Spasial Baru."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import format_num, format_pct, format_pct_1, format_rp, pretty_feature_name


def render_prediction_tab(meta: dict, scaler, kmeans) -> None:
    df_prov = meta["df_prov"]
    cluster_info = meta["cluster_info"]
    ordered_clusters = meta["ordered_clusters"]
    color_map = meta["color_map"]
    eval_m = meta["eval_metrics"]
    expected_features = meta["expected_features"]
    price_features = meta["price_features"]
    active_scaler = meta.get("spatial_scaler", scaler)

    st.subheader("🔮 Simulasi Prediksi Klaster Spasial Baru")
    st.write(
        "Masukkan estimasi rata-rata harga pangan (Rp/kg) dan tingkat volatilitas (CV) "
        "untuk memprediksi wilayah simulasi masuk ke klaster mana."
    )

    def set_preset_values(values_dict: dict) -> None:
        for col_name in price_features:
            st.session_state[f"sim_{col_name}"] = int(round(float(values_dict[col_name])))
        st.session_state["sim_avg_volatility_cv"] = round(float(values_dict["avg_volatility_cv"]), 3)

    def apply_national_preset() -> None:
        means_dict = {col_name: float(df_prov[col_name].mean()) for col_name in expected_features}
        set_preset_values(means_dict)

    def apply_province_preset(prov_name: str) -> None:
        row = df_prov[df_prov["province_name"] == prov_name]
        if not row.empty:
            set_preset_values(row.iloc[0][expected_features].to_dict())

    for col_name in price_features:
        sk = f"sim_{col_name}"
        if sk not in st.session_state:
            st.session_state[sk] = int(round(float(df_prov[col_name].mean())))
    if "sim_avg_volatility_cv" not in st.session_state:
        st.session_state["sim_avg_volatility_cv"] = round(float(df_prov["avg_volatility_cv"].mean()), 3)

    st.markdown("**Preset Cepat:**")
    pc1, pc2, pc3, pc4 = st.columns(4)
    pc1.button("🌐 Rata-rata Nasional", on_click=apply_national_preset, width="stretch")
    if "Jawa Timur" in df_prov["province_name"].values:
        pc2.button(
            "🟢 Contoh: Jawa Timur",
            on_click=apply_province_preset,
            args=("Jawa Timur",),
            width="stretch",
        )
    if "DKI Jakarta" in df_prov["province_name"].values:
        pc3.button(
            "🟡 Contoh: DKI Jakarta",
            on_click=apply_province_preset,
            args=("DKI Jakarta",),
            width="stretch",
        )
    if "Papua" in df_prov["province_name"].values:
        pc4.button(
            "🔴 Contoh: Papua",
            on_click=apply_province_preset,
            args=("Papua",),
            width="stretch",
        )

    st.write("")
    in_col_a, in_col_b = st.columns(2)
    for idx, feat in enumerate(price_features):
        target_col = in_col_a if idx % 2 == 0 else in_col_b
        target_col.number_input(
            f"Rata-rata Harga {pretty_feature_name(feat)} (Rp/kg)",
            min_value=0,
            step=1,
            key=f"sim_{feat}",
        )

    st.slider(
        "Estimasi Nilai Volatilitas Harga (CV)",
        min_value=0.0,
        max_value=1.0,
        step=0.001,
        format="%.3f",
        key="sim_avg_volatility_cv",
        help="Koefisien Variasi (rasio simpangan baku terhadap rata-rata harga). Contoh: 0.18 = 18%.",
    )

    if st.button("🔮 Prediksi Klaster", type="primary", width="stretch"):
        input_values = [st.session_state[f"sim_{col}"] for col in expected_features]
        input_df = pd.DataFrame([input_values], columns=expected_features)

        scaled_input = active_scaler.transform(input_df)
        pred_cluster = int(kmeans.predict(scaled_input)[0])
        pred_info = cluster_info[pred_cluster]
        sim_mean_price = float(np.mean([st.session_state[f"sim_{c}"] for c in price_features]))

        centroid_dists = np.linalg.norm(kmeans.cluster_centers_ - scaled_input[0], axis=1)
        inv_sq = 1.0 / (centroid_dists**2 + 1e-9)
        memberships = inv_sq / inv_sq.sum()

        sorted_cids = sorted(ordered_clusters, key=lambda c: memberships[c], reverse=True)
        second_cluster = sorted_cids[1] if len(sorted_cids) > 1 else pred_cluster
        second_info = cluster_info[second_cluster]

        pred_conf = float(memberships[pred_cluster])
        second_conf = float(memberships[second_cluster])
        margin_conf = max(0.0, pred_conf - second_conf)
        rel_closer_ratio = max(
            0.0,
            (float(centroid_dists[second_cluster]) - float(centroid_dists[pred_cluster]))
            / max(float(centroid_dists[second_cluster]), 1e-9),
        )

        if pred_conf >= 0.70:
            conf_level = "Keyakinan Tinggi"
        elif pred_conf >= 0.50:
            conf_level = "Keyakinan Cukup Kuat"
        else:
            conf_level = "Zona Transisi / Perbatasan"

        st.markdown(
            f"""
            <div class="prediction-card" style="border-left: 6px solid {pred_info['color']}; background-color: {pred_info['bg']};">
                <div class="prediction-label">Hasil Prediksi Model K-Means</div>
                <div class="prediction-title" style="color: {pred_info['color']};">
                    {pred_info['label']}
                </div>
                <span class="confidence-badge" style="background-color: {pred_info['color']};">
                    Tingkat Kecocokan: {format_pct_1(pred_conf)} ({conf_level})
                </span>
                <p class="prediction-desc">
                    {pred_info['desc']}<br>
                    <strong>Rata-rata harga 10 komoditas simulasi:</strong> {format_rp(sim_mean_price)}/kg ·
                    <strong>Volatilitas (CV):</strong> {format_pct(float(st.session_state['sim_avg_volatility_cv']))}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cm1, cm2, cm3 = st.columns(3)
        cm1.metric(
            "Persentase Kelas Terpilih",
            format_pct_1(pred_conf),
            conf_level,
            delta_color="off",
        )
        cm2.metric(
            "Keunggulan atas Alternatif Terdekat",
            f"+{format_pct_1(margin_conf)}",
            f"Lebih dekat {format_pct_1(rel_closer_ratio)} ke centroid",
            delta_color="off",
        )
        cm3.metric(
            "Validitas Model Global",
            format_pct_1(eval_m["positive_silhouette_ratio"]),
            f"Silhouette {format_num(eval_m['silhouette_score'], 3)} · {eval_m['positive_silhouette_count']}/{eval_m['total_provinces']} prov.",
            delta_color="off",
        )

        conf_df = pd.DataFrame(
            [
                {
                    "klaster": cluster_info[cid]["label"],
                    "persen": float(memberships[cid] * 100.0),
                    "label_persen": format_pct_1(float(memberships[cid])),
                }
                for cid in sorted_cids
            ]
        )
        fig_conf = px.bar(
            conf_df,
            x="persen",
            y="klaster",
            color="klaster",
            orientation="h",
            title="Distribusi Persentase Kecocokan di Semua Klaster",
            labels={"persen": "Tingkat Kecocokan (%)", "klaster": ""},
            color_discrete_map=color_map,
            category_orders={"klaster": [cluster_info[cid]["label"] for cid in sorted_cids]},
            template="plotly_white",
            text="label_persen",
        )
        fig_conf.update_traces(textposition="outside", cliponaxis=False)
        fig_conf.update_layout(
            separators=",.",
            showlegend=False,
            xaxis=dict(range=[0, 114], ticksuffix="%", gridcolor="#E2E8F0"),
            yaxis=dict(autorange="reversed", title=""),
            margin=dict(l=10, r=55, t=45, b=20),
            height=220,
        )
        st.plotly_chart(fig_conf, width="stretch")

        # Top 3 faktor pendorong utama berdasarkan nilai |z-score|
        z_scores = scaled_input[0]
        top_idx = np.argsort(np.abs(z_scores))[::-1][:3]
        driver_items = []
        for idx_f in top_idx:
            fname = expected_features[idx_f]
            display_name = (
                "Volatilitas Harga (CV)"
                if fname == "avg_volatility_cv"
                else pretty_feature_name(fname)
            )
            z_val = float(z_scores[idx_f])
            direction = "di atas" if z_val >= 0 else "di bawah"
            sign = "+" if z_val >= 0 else ""
            driver_items.append(
                f"{display_name} ({direction} rata-rata nasional, {sign}{format_num(z_val, 2)}σ)"
            )
        drivers_text = ", ".join(driver_items)

        borderline_note = ""
        if pred_conf < 0.50:
            borderline_note = (
                f" <em>Catatan:</em> profil ini berada di zona transisi sehingga perubahan kecil harga "
                f"dapat menggesernya ke klaster alternatif."
            )

        st.markdown(
            f"""
            <div class="statement-box" style="border-left-color: {pred_info['color']};">
                <div class="statement-box-title">💡 Kesimpulan & Pernyataan Analisis</div>
                <ul>
                    <li>
                        <strong>Kesimpulan Keyakinan:</strong> Profil simulasi ini memiliki kecocokan
                        <strong>{format_pct_1(pred_conf)} ({conf_level})</strong> terhadap
                        <strong>{pred_info['label']}</strong>, unggul <strong>+{format_pct_1(margin_conf)}</strong>
                        dibanding kandidat terdekat kedua (<strong>{second_info['label']}</strong>,
                        {format_pct_1(second_conf)}).{borderline_note}
                    </li>
                    <li>
                        <strong>Faktor Pendorong Utama:</strong> {drivers_text}.
                    </li>
                    <li>
                        <strong>Rekomendasi Praktis:</strong> {pred_info['recommendation']}
                    </li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("ℹ️ Metodologi Perhitungan Persentase Kecocokan"):
            st.markdown(
                "Persentase kecocokan dihitung menggunakan pendekatan **Fuzzy Membership berbasis jarak "
                "Euclidean kuadrat terbalik (*Inverse-Squared Distance*)** pada ruang fitur terstandardisasi K-Means:"
            )
            st.latex(r"p_k = \frac{1 / d_k^2}{\sum_{j=1}^{K} 1 / d_j^2}")
            st.markdown(
                "- `d_k` adalah jarak profil input simulasi ke centroid klaster ke-`k` di ruang z-score.\n"
                "- Karena K-Means merupakan algoritma *unsupervised learning* (tanpa label kelas latih), "
                "angka ini menunjukkan **tingkat keyakinan/kecocokan relatif** terhadap setiap klaster, "
                "bukan akurasi klasifikasi *supervised*.\n"
                "- Kualitas pemisahan model secara keseluruhan divalidasi dengan **Silhouette Score** "
                f"(`{format_num(eval_m['silhouette_score'], 3)}`), **Davies-Bouldin Index** "
                f"(`{format_num(eval_m['davies_bouldin_index'], 3)}`), dan persentase provinsi bersilhouette positif "
                f"(**{format_pct_1(eval_m['positive_silhouette_ratio'])}**)."
            )

        scaled_provs = active_scaler.transform(df_prov[expected_features])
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
        st.dataframe(styled_top3, hide_index=True, width="stretch")
