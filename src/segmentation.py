"""Segmentación de clientes: K-Means vs clustering jerárquico + perfilamiento."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import FIG_DIR, RANDOM_STATE, REP_DIR

SEG_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "n_services", "contract_months"]


def choose_k(X: np.ndarray, k_range=range(3, 8)) -> tuple[int, pd.DataFrame]:
    """Elige k por silueta (rango 3-7 para tener segmentos accionables)."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, km.labels_, sample_size=4000, random_state=RANDOM_STATE),
        })
    res = pd.DataFrame(rows)
    return int(res.loc[res["silhouette"].idxmax(), "k"]), res


def run_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    X = StandardScaler().fit_transform(df[SEG_FEATURES])

    k, scores = choose_k(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    ari = adjusted_rand_score(km.labels_, hc.labels_)
    print(f"[segmentación] k elegido = {k} | ARI K-Means vs jerárquico = {ari:.3f}")

    out = df.copy()
    out["segment"] = km.labels_
    out["segment_hc"] = hc.labels_

    profile = out.groupby("segment").agg(
        clientes=("Churn", "size"),
        churn_rate=("Churn", "mean"),
        tenure_media=("tenure", "mean"),
        cargo_mensual=("MonthlyCharges", "mean"),
        n_servicios=("n_services", "mean"),
        contrato_meses=("contract_months", "mean"),
    ).round(3)
    profile["pct_clientes"] = (profile["clientes"] / len(out)).round(3)
    profile.to_csv(REP_DIR / "segment_profile.csv")
    scores.to_csv(REP_DIR / "kmeans_selection.csv", index=False)
    print(profile.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(scores["k"], scores["inertia"], marker="o")
    ax[0].set(title="Método del codo", xlabel="k", ylabel="Inercia")
    ax[1].plot(scores["k"], scores["silhouette"], marker="o", color="tab:orange")
    ax[1].set(title="Coeficiente de silueta", xlabel="k", ylabel="Silueta")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_k_selection.png", dpi=150)
    plt.close(fig)

    coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=out["segment"],
                    palette="tab10", s=12, alpha=0.7, ax=ax)
    ax.set(title="Segmentos de clientes (proyección PCA)", xlabel="PC1", ylabel="PC2")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_segments_pca.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=profile.index, y=profile["churn_rate"], color="tab:red", ax=ax)
    ax.axhline(out["Churn"].mean(), ls="--", color="gray", label="Churn global")
    ax.set(title="Tasa de churn por segmento", xlabel="Segmento", ylabel="Churn rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_segment_churn.png", dpi=150)
    plt.close(fig)
    return out
