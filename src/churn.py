"""Predicción de churn: regresión logística, Random Forest y XGBoost + SHAP."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             average_precision_score, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import FIG_DIR, MODEL_DIR, OUT_DIR, RANDOM_STATE, REP_DIR

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "n_services", "contract_months"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]


def build_pipeline(model) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", prep), ("model", model)])


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE),
    }


def best_f1_threshold(y_true, proba) -> float:
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


def run_churn(df: pd.DataFrame) -> pd.DataFrame:
    X, y = df[NUMERIC + CATEGORICAL], df["Churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results, fitted, curves = [], {}, {}
    for name, model in get_models().items():
        pipe = build_pipeline(model)
        cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)

        # Umbral óptimo (F1) elegido con predicciones out-of-fold del train: sin fuga al test.
        oof_tr = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = best_f1_threshold(y_tr, oof_tr)

        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        rep = classification_report(y_te, proba >= thr, output_dict=True, zero_division=0)
        results.append({
            "model": name,
            "cv_roc_auc_mean": cv_auc.mean(),
            "cv_roc_auc_std": cv_auc.std(),
            "test_roc_auc": roc_auc_score(y_te, proba),
            "test_pr_auc": average_precision_score(y_te, proba),
            "threshold": thr,
            "precision_churn": rep["1"]["precision"],
            "recall_churn": rep["1"]["recall"],
            "f1_churn": rep["1"]["f1-score"],
        })
        fitted[name], curves[name] = pipe, proba

    res = pd.DataFrame(results).round(4).set_index("model")
    res.to_csv(REP_DIR / "model_comparison.csv")
    print("[churn] comparación de modelos")
    print(res.to_string())

    best_name = res["cv_roc_auc_mean"].idxmax()
    best_thr = float(res.loc[best_name, "threshold"])
    print(f"[churn] mejor modelo por CV ROC-AUC: {best_name} (umbral={best_thr:.3f})")

    # --- Curvas ROC y matriz de confusión
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in curves.items():
        RocCurveDisplay.from_predictions(y_te, proba, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("Curvas ROC (test)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_roc_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_te, curves[best_name] >= best_thr, display_labels=["Se queda", "Churn"], ax=ax)
    ax.set_title(f"Matriz de confusión – {best_name}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --- Interpretabilidad con SHAP (sobre XGBoost)
    try:
        import shap
        xgb = fitted["XGBoost"]
        Xs = xgb.named_steps["prep"].transform(X_te)
        names = xgb.named_steps["prep"].get_feature_names_out()
        sv = shap.TreeExplainer(xgb.named_steps["model"]).shap_values(Xs)
        plt.figure()
        shap.summary_plot(sv, Xs, feature_names=names, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "07_shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        top = (pd.Series(np.abs(sv).mean(axis=0), index=names)
               .sort_values(ascending=False).head(10).round(4))
        top.to_csv(REP_DIR / "shap_top_features.csv", header=["mean_abs_shap"])
        print("[churn] top variables SHAP:\n", top.to_string())
    except Exception as exc:  # SHAP es opcional: no debe romper el pipeline
        print(f"[churn] SHAP omitido: {exc}")

    # --- Riesgo out-of-fold para TODOS los clientes (insumo del A/B test)
    best_pipe = build_pipeline(get_models()[best_name])
    oof_all = cross_val_predict(best_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    out = df.copy()
    out["churn_risk"] = oof_all
    out[["customerID", "Churn", "churn_risk"]].to_csv(OUT_DIR / "predictions.csv", index=False)

    final = build_pipeline(get_models()[best_name]).fit(X, y)
    joblib.dump(final, MODEL_DIR / "churn_model.joblib")
    (REP_DIR / "best_model.json").write_text(
        json.dumps({"model": best_name, "threshold": best_thr}, indent=2))
    return out
