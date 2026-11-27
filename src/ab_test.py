"""Simulación de campaña de retención + A/B testing riguroso.

IMPORTANTE: el efecto del tratamiento es SIMULADO (no existe una campaña real en el
dataset). Sirve para demostrar el diseño experimental: tamaño de muestra, aleatorización,
prueba de hipótesis, intervalo de confianza, potencia y validación A/A.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (confint_proportions_2indep,
                                          proportion_effectsize, proportions_ztest)

from .config import FIG_DIR, RANDOM_STATE, REP_DIR


def required_sample_size(p0: float, rel_mde: float, alpha=0.05, power=0.80) -> int:
    """Clientes necesarios POR GRUPO para detectar una reducción relativa `rel_mde`."""
    p1 = p0 * (1 - rel_mde)
    es = proportion_effectsize(p0, p1)
    n = NormalIndPower().solve_power(effect_size=es, alpha=alpha, power=power,
                                     ratio=1.0, alternative="two-sided")
    return int(np.ceil(n))


def aa_false_positive_rate(p: float, n: int, sims: int = 2000, alpha=0.05, seed=RANDOM_STATE) -> float:
    """Validación A/A: sin efecto real, la tasa de rechazos debe rondar alpha."""
    rng = np.random.default_rng(seed)
    a, b = rng.binomial(n, p, sims), rng.binomial(n, p, sims)
    pooled = (a + b) / (2 * n)
    se = np.sqrt(2 * pooled * (1 - pooled) / n)
    z = (a - b) / n / np.where(se == 0, np.nan, se)
    return float(np.nanmean(np.abs(z) > 1.959964))


def run_ab_test(df: pd.DataFrame, top_pct: float = 0.30, save_rate: float = 0.15,
                alpha: float = 0.05, power: float = 0.80, seed: int = RANDOM_STATE) -> dict:
    rng = np.random.default_rng(seed)

    # 1) Población objetivo: clientes de mayor riesgo (predicción out-of-fold).
    cutoff = df["churn_risk"].quantile(1 - top_pct)
    target = df[df["churn_risk"] >= cutoff].copy()

    # 2) Aleatorización 50/50.
    target["group"] = rng.permutation(np.r_[np.zeros(len(target) // 2, int),
                                            np.ones(len(target) - len(target) // 2, int)])

    # 3) Efecto simulado: cada cliente que se iría es "salvado" con prob. = save_rate.
    saved = (rng.random(len(target)) < save_rate) & (target["group"] == 1)
    target["churned_after"] = np.where(saved, 0, target["Churn"])

    ctrl, trt = target[target["group"] == 0], target[target["group"] == 1]
    n_c, n_t = len(ctrl), len(trt)
    x_c, x_t = int(ctrl["churned_after"].sum()), int(trt["churned_after"].sum())
    p_c, p_t = x_c / n_c, x_t / n_t

    # 4) Prueba de hipótesis, IC y chi-cuadrado de contraste.
    z, p_val = proportions_ztest([x_t, x_c], [n_t, n_c], alternative="two-sided")
    ci_low, ci_high = confint_proportions_2indep(x_t, n_t, x_c, n_c, method="wald", alpha=alpha)
    chi_p = chi2_contingency(np.array([[x_t, n_t - x_t], [x_c, n_c - x_c]]))[1]

    # 5) Diseño: tamaño de muestra requerido y potencia alcanzada.
    n_req = required_sample_size(p_c, rel_mde=save_rate, alpha=alpha, power=power)
    achieved_power = NormalIndPower().power(
        proportion_effectsize(p_c, p_t), nobs1=n_t, ratio=n_c / n_t, alpha=alpha)
    aa_fpr = aa_false_positive_rate(p_c, min(n_c, n_t), alpha=alpha)

    result = {
        "poblacion_objetivo": int(len(target)),
        "umbral_riesgo": round(float(cutoff), 4),
        "n_control": n_c, "n_tratamiento": n_t,
        "churn_control": round(p_c, 4), "churn_tratamiento": round(p_t, 4),
        "diferencia_absoluta": round(p_t - p_c, 4),
        "reduccion_relativa": round((p_c - p_t) / p_c, 4),
        "ic95_diferencia": [round(ci_low, 4), round(ci_high, 4)],
        "z": round(float(z), 3), "p_valor_ztest": float(p_val), "p_valor_chi2": float(chi_p),
        "significativo": bool(p_val < alpha),
        "n_requerido_por_grupo": n_req,
        "potencia_alcanzada": round(float(achieved_power), 4),
        "aa_tasa_falsos_positivos": round(aa_fpr, 4),
        "clientes_salvados_por_cada_100_tratados": round(100 * (p_c - p_t), 1),
    }
    (REP_DIR / "ab_test_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print("[A/B]", json.dumps(result, indent=2, ensure_ascii=False))

    # --- Figuras: curva de potencia e IC del efecto
    ns = np.arange(50, max(n_req * 2, 600), 25)
    es = proportion_effectsize(p_c, p_c * (1 - save_rate))
    pw = [NormalIndPower().power(es, nobs1=n, ratio=1.0, alpha=alpha) for n in ns]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ns, pw)
    ax[0].axhline(power, ls="--", color="gray")
    ax[0].axvline(n_req, ls=":", color="tab:red", label=f"n requerido = {n_req}")
    ax[0].set(title="Curva de potencia (por grupo)", xlabel="Clientes por grupo", ylabel="Potencia")
    ax[0].legend()
    diff = p_t - p_c
    ax[1].errorbar([0], [diff], yerr=[[diff - ci_low], [ci_high - diff]], fmt="o", capsize=6)
    ax[1].axhline(0, color="gray", ls="--")
    ax[1].set(title="Diferencia de churn (trat. − control) e IC 95%", xticks=[], ylabel="Δ churn")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_ab_test.png", dpi=150)
    plt.close(fig)
    return result
