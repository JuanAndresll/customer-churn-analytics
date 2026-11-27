"""Análisis de profundización de producto: ¿más servicios = menos churn?"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, spearmanr

from .config import FIG_DIR, REP_DIR


def run_deepening(df: pd.DataFrame) -> pd.DataFrame:
    tbl = df.groupby("n_services").agg(
        clientes=("Churn", "size"), churn_rate=("Churn", "mean")
    ).round(3)
    tbl.to_csv(REP_DIR / "deepening_churn.csv")

    rho, p_rho = spearmanr(df["n_services"], df["Churn"])
    chi2, p_chi, *_ = chi2_contingency(pd.crosstab(df["n_services"], df["Churn"]))
    print(f"[profundización] Spearman rho={rho:.3f} (p={p_rho:.2e}) | chi2 p={p_chi:.2e}")
    print(tbl.to_string())

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=tbl.index, y=tbl["churn_rate"], color="tab:blue", ax=ax)
    ax.set(title="Churn según número de servicios contratados",
           xlabel="N.º de servicios", ylabel="Churn rate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_deepening.png", dpi=150)
    plt.close(fig)
    return tbl
