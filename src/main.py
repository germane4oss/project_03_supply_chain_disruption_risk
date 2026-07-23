# Entry point for the Supply Chain Disruption Risk project.
# Runs the full pipeline (from supply_chain_analysis.py) and saves the
# supporting charts to outputs/.
#
# Run from the project folder with:  python src/main.py

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from supply_chain_analysis import run_pipeline, scale_features, load_data

OUTPUTS = Path(__file__).parents[1] / "outputs"


def make_plots(df, explained, k_range, inertias, silhouettes):
    """Save the four charts that justify the clustering decisions."""
    OUTPUTS.mkdir(exist_ok=True)

    # 1) Scree plot: variance captured by each principal component.
    plt.figure(figsize=(8, 5))
    plt.bar(range(1, len(explained) + 1), explained, color="steelblue")
    plt.xlabel("Principal component")
    plt.ylabel("Share of variance")
    plt.title("PCA scree plot - a few components carry most of the story")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "pca_scree.png")
    plt.close()

    # 2) Elbow + silhouette curves for choosing K.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(k_range, inertias, "bx-")
    axes[0].set_xlabel("K"); axes[0].set_ylabel("distortion (inertia)")
    axes[0].set_title("Elbow plot")
    axes[1].plot(k_range, silhouettes, "ro-")
    axes[1].set_xlabel("K"); axes[1].set_ylabel("silhouette score")
    axes[1].set_title("Silhouette by K")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "k_selection.png")
    plt.close()

    # 3) Supplier map: PCA components 1-2 colored by risk cluster.
    X, _ = scale_features(df)
    from sklearn.decomposition import PCA
    X_pca = PCA(n_components=2, random_state=42).fit_transform(X)
    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df["risk_cluster"],
                          cmap="tab10", alpha=0.8)
    plt.colorbar(scatter, label="risk cluster")
    plt.xlabel("PC1 (overall reliability axis)")
    plt.ylabel("PC2")
    plt.title("Suppliers in PCA space, colored by cluster")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "supplier_clusters.png")
    plt.close()

    # 4) Lane risk table as a simple bar chart of lane on-time rates.
    lanes = df.groupby(["origin_region", "destination_region"])["on_time_delivery_pct"].mean().sort_values()
    plt.figure(figsize=(9, 5))
    labels = [f"{o} -> {d}" for o, d in lanes.index]
    plt.barh(labels, lanes.values, color=["crimson" if v < 87 else "seagreen" for v in lanes.values])
    plt.xlabel("average on-time delivery %")
    plt.title("Lane risk: red lanes run below 87% on-time")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "lane_risk.png")
    plt.close()

    print(f"Saved 4 charts to {OUTPUTS}/")


if __name__ == "__main__":
    df, profile, lanes, k_data, explained, best_k = run_pipeline()
    make_plots(df, explained, k_data[0], k_data[1], k_data[2])
