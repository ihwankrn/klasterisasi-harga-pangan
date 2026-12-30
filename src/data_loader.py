"""Fungsi pemuatan dataset, model K-Means, dan penyusunan metadata klaster."""

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLEAN_DATA_PATH,
    KMEANS_PATH,
    PROVINCE_CLUSTER_PATH,
    SCALER_PATH,
    TIER_TEMPLATES,
    YEARLY_CLUSTER_PATH,
)


@st.cache_data(show_spinner="Memuat dataset harga pangan...")
def load_data():
    df_clean = pd.read_csv(CLEAN_DATA_PATH)
    df_clean["observed_on"] = pd.to_datetime(df_clean["observed_on"])
    df_clean = df_clean.sort_values("observed_on").reset_index(drop=True)

    df_prov = pd.read_csv(PROVINCE_CLUSTER_PATH)
    df_yearly = pd.read_csv(YEARLY_CLUSTER_PATH) if YEARLY_CLUSTER_PATH.exists() else None
    return df_clean, df_prov, df_yearly


@st.cache_resource(show_spinner="Memuat model K-Means...")
def load_models():
    scaler = joblib.load(SCALER_PATH)
    kmeans = joblib.load(KMEANS_PATH)
    return scaler, kmeans


def build_cluster_metadata(
    df_prov: pd.DataFrame, df_yearly: pd.DataFrame | None, scaler, kmeans=None
) -> dict:
    prov_copy = df_prov.copy()
    prov_copy["cluster"] = prov_copy["cluster"].astype(int)

    cluster_means = prov_copy.groupby("cluster")["overall_mean_price"].mean().sort_values()
    ordered_clusters = [int(c) for c in cluster_means.index]

    cluster_info = {}
    for rank, cid in enumerate(ordered_clusters):
        tpl = TIER_TEMPLATES[min(rank, len(TIER_TEMPLATES) - 1)]
        sub = prov_copy[prov_copy["cluster"] == cid]
        cluster_info[cid] = {
            "cluster": cid,
            "tier": tpl["tier"],
            "label": f"Klaster {cid} — {tpl['tier']}",
            "color": tpl["color"],
            "bg": tpl["bg"],
            "desc": tpl["desc"],
            "recommendation": tpl["recommendation"],
            "count": int(len(sub)),
            "share_ratio": float(len(sub) / len(prov_copy)),
            "mean_price": float(sub["overall_mean_price"].mean()),
            "mean_cv": float(sub["avg_volatility_cv"].mean()),
            "rank": rank,
        }

    category_order = [cluster_info[c]["label"] for c in ordered_clusters]
    color_map = {cluster_info[c]["label"]: cluster_info[c]["color"] for c in ordered_clusters}

    prov_copy["cluster_label"] = prov_copy["cluster"].map(lambda c: cluster_info[c]["label"])

    yearly_copy = None
    if df_yearly is not None:
        yearly_copy = df_yearly.copy()
        yearly_copy["cluster"] = yearly_copy["cluster"].astype(int)
        yearly_copy["cluster_label"] = yearly_copy["cluster"].map(lambda c: cluster_info[c]["label"])

    if hasattr(scaler, "feature_names_in_"):
        expected_features = list(scaler.feature_names_in_)
    else:
        expected_features = [c for c in prov_copy.columns if c.startswith("mean_")] + [
            "avg_volatility_cv"
        ]

    price_features = [c for c in expected_features if c.startswith("mean_")]

    # models/scaler.pkl ter-fit pada panel tahunan (340 baris), sedangkan
    # models/kmeans_model.pkl dilatih pada data spasial provinsi (34 baris).
    # Jika jumlah sampel scaler tidak cocok, fit StandardScaler pada data provinsi
    # agar transformasi fitur 100% konsisten dengan ruang fitur kmeans_model.pkl.
    saved_n = getattr(scaler, "n_samples_seen_", None)
    if saved_n != len(prov_copy):
        spatial_scaler = StandardScaler().fit(prov_copy[expected_features])
    else:
        spatial_scaler = scaler

    X_scaled = spatial_scaler.transform(prov_copy[expected_features])
    labels = prov_copy["cluster"].to_numpy()
    sil_score = float(silhouette_score(X_scaled, labels))
    sil_samples = silhouette_samples(X_scaled, labels)
    pos_sil_count = int((sil_samples > 0).sum())
    pos_sil_ratio = float(pos_sil_count / len(prov_copy))
    dbi_score = float(davies_bouldin_score(X_scaled, labels))
    chi_score = float(calinski_harabasz_score(X_scaled, labels))
    consistency_count = (
        int((kmeans.predict(X_scaled) == labels).sum()) if kmeans is not None else len(prov_copy)
    )
    consistency_ratio = float(consistency_count / len(prov_copy))

    return {
        "df_prov": prov_copy,
        "df_yearly": yearly_copy,
        "ordered_clusters": ordered_clusters,
        "cluster_info": cluster_info,
        "category_order": category_order,
        "color_map": color_map,
        "expected_features": expected_features,
        "price_features": price_features,
        "spatial_scaler": spatial_scaler,
        "eval_metrics": {
            "silhouette_score": sil_score,
            "positive_silhouette_count": pos_sil_count,
            "positive_silhouette_ratio": pos_sil_ratio,
            "davies_bouldin_index": dbi_score,
            "calinski_harabasz_index": chi_score,
            "consistency_count": consistency_count,
            "consistency_ratio": consistency_ratio,
            "total_provinces": int(len(prov_copy)),
        },
    }
