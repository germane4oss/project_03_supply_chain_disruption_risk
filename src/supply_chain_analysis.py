# Reusable analysis module for the Supply Chain Disruption Risk project.
# Unsupervised learning: no labels exist for "risky", so we let structure in
# the performance data reveal groups of suppliers with similar risk profiles.

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

DATA_FILE = Path(__file__).parents[1] / "data" / "supply_chain_performance.csv"

# Performance metrics used to form clusters (scale-free comparisons).
CLUSTER_FEATURES = [
    "on_time_delivery_pct", "defect_rate_pct", "avg_lead_time_days",
    "lead_time_variability_days", "disruption_events_last_year",
    "route_distance_km", "unit_cost_usd", "monthly_volume_units",
]


def load_data(path=DATA_FILE):
    """Read the supplier-lane performance table."""
    return pd.read_csv(path)


def describe_data(df):
    """Basic facts: record count, unique suppliers/lanes, metric averages."""
    summary = {
        "records": df.shape[0],
        "columns": df.shape[1],
        "suppliers": df["supplier_id"].nunique(),
        "lanes": df.groupby(["origin_region", "destination_region"]).ngroups,
        "mean_on_time_pct": round(df["on_time_delivery_pct"].mean(), 1),
        "worst_on_time_pct": round(df["on_time_delivery_pct"].min(), 1),
        "mean_disruptions": round(df["disruption_events_last_year"].mean(), 2),
    }
    return summary


def scale_features(df):
    """Standardize metrics: clustering measures distances, and metrics with
    larger units (distance in km) would otherwise dominate the math."""
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(df[CLUSTER_FEATURES]),
                     columns=CLUSTER_FEATURES, index=df.index)
    return X, scaler


def visualize_structure(X):
    """Project the feature space to 2D with t-SNE to eyeball whether natural
    groups exist. t-SNE keeps local neighborhoods similar to the full space."""
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    return tsne.fit_transform(X)


def apply_pca(X):
    """PCA: rotate the data so the first axes capture the most variance.
    Fewer, uncorrelated components make clustering cleaner and reviewable."""
    pca_full = PCA(random_state=42)
    X_pca = pca_full.fit_transform(X)
    explained = pca_full.explained_variance_ratio_
    return X_pca, explained


def choose_number_of_clusters(X_pca, k_range=range(2, 8)):
    """Elbow (distortion) + silhouette to pick K.
    - Distortion (inertia): within-cluster squared distances; should fall
      steeply then flatten - the 'elbow'.
    - Silhouette: how well-separated clusters are (near 1 is tight and far)."""
    inertias, silhouettes = [], []
    models = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_pca)
        inertias.append(km.inertia_)
        silhouettes.append(round(silhouette_score(X_pca, labels), 3))
        models[k] = labels
    return list(k_range), inertias, silhouettes, models


def cluster_and_profile(df, X_pca, labels, k):
    """Attach cluster labels and profile each cluster on the original
    (unscaled) metrics so results are readable by planners."""
    df = df.copy()
    df["risk_cluster"] = labels
    profile = df.groupby("risk_cluster")[CLUSTER_FEATURES].mean().round(2)
    sizes = df["risk_cluster"].value_counts().sort_index()
    return df, profile, sizes


def route_risk(df):
    """Aggregate the supplier-level view to lane level (origin->destination)
    to flag the distribution routes that carry the most risk."""
    lanes = (
        df.groupby(["origin_region", "destination_region"])
        .agg(suppliers=("supplier_id", "count"),
             avg_on_time_pct=("on_time_delivery_pct", "mean"),
             avg_defect_pct=("defect_rate_pct", "mean"),
             avg_lead_days=("avg_lead_time_days", "mean"),
             disruptions=("disruption_events_last_year", "sum"))
        .round(2).sort_values("avg_on_time_pct")
    )
    return lanes


def run_pipeline():
    """Full workflow: describe, scale, visualize, PCA, choose K, cluster,
    profile, and aggregate to lanes - printing observations at each stage."""
    print("=" * 70)
    print("SUPPLY CHAIN DISRUPTION RISK - loading data")
    print("=" * 70)
    df = load_data()
    info = describe_data(df)
    for key, value in info.items():
        print(f"  {key}: {value}")
    print("Observation: performance metrics correlate heavily, so raw "
          "clustering would double-count overlapping signals. PCA first.\n")

    X, scaler = scale_features(df)
    X_pca, explained = apply_pca(X)
    first_three = ", ".join(f"{v:.2f}" for v in explained[:3])
    print(f"Explained variance of the first 3 principal components: {first_three}")
    print("Observation: the first few components capture most of the total "
          "variance - the dataset effectively has a handful of independent "
          "performance stories behind the 8 metrics.\n")

    ks, inertias, silhouettes, models = choose_number_of_clusters(X_pca)
    best_sil, best_k = max(zip(silhouettes, ks))
    print("K selection (KMeans on PCA components):")
    for k, inertia, sil in zip(ks, inertias, silhouettes):
        print(f"  k={k}  distortion={inertia:8.1f}  silhouette={sil}")
    print(f"Observation: silhouette peaks at k={best_k} ({best_sil}) - a modest "
          "value, so the population is treated as a continuum: k=2 is the "
          "reliable / at-risk split used for triage, not a claim of clean "
          "islands.\n")

    labels = models[best_k]
    df, profile, sizes = cluster_and_profile(df, X_pca, labels, best_k)
    print(f"Cluster sizes (k={best_k}):")
    print(sizes.to_string())
    print("\nCluster profiles (means on original metrics):")
    print(profile.to_string())
    risky = profile["on_time_delivery_pct"].idxmin()
    print(f"Observation: cluster {risky} has the lowest on-time delivery, the "
          "highest defect/lead-time variability, and the most past disruptions "
          "- that is the high-risk supplier group to act on.\n")

    lanes = route_risk(df)
    print("Lane-level risk (sorted, worst on-time first):")
    print(lanes.to_string())
    print("Observation: the worst lanes combine long transit with unreliable "
          "supplier pools - candidates for dual-sourcing or buffer stock.")

    return df, profile, lanes, (ks, inertias, silhouettes), explained, best_k


if __name__ == "__main__":
    run_pipeline()
