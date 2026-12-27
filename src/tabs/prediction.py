"""Tab 4: Simulasi Prediksi Klaster Spasial Baru."""

import numpy as np
import pandas as pd
import streamlit as st

from src.config import format_pct, format_rp, pretty_feature_name


def render_prediction_tab(meta: dict, scaler, kmeans) -> None:
    df_prov = meta["df_prov"]
    cluster_info = meta["cluster_info"]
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

    if st.button("🔮 Prediksi Klaster", type="primary", use_container_width=True):
        input_values = [st.session_state[f"sim_{col}"] for col in expected_features]
        input_df = pd.DataFrame([input_values], columns=expected_features)

        scaled_input = active_scaler.transform(input_df)
        pred_cluster = int(kmeans.predict(scaled_input)[0])
        pred_info = cluster_info[pred_cluster]
        sim_mean_price = float(np.mean([st.session_state[f"sim_{c}"] for c in price_features]))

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
        st.dataframe(styled_top3, hide_index=True, use_container_width=True)
