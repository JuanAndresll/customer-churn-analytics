"""Descarga (vía HTTP), limpieza e ingeniería de variables."""
import pandas as pd
import requests

from .config import DATA_URL, RAW_FILE

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}


def download_data(force: bool = False):
    """Descarga el CSV público y lo cachea en data/raw/."""
    if RAW_FILE.exists() and not force:
        return RAW_FILE
    try:
        resp = requests.get(
            DATA_URL,
            timeout=30,
            headers={"User-Agent": "churn-analytics-portfolio/1.0"},
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"No se pudo descargar el dataset desde {DATA_URL}. "
            f"Descárgalo manualmente y guárdalo en {RAW_FILE}."
        ) from exc
    RAW_FILE.write_bytes(resp.content)
    return RAW_FILE


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza básica y variables derivadas."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # TotalCharges viene como texto y con vacíos para clientes con tenure = 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    df["Churn"] = (df["Churn"].str.strip() == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    # Profundización de producto: cuántos servicios tiene contratados.
    n_services = sum((df[c] == "Yes").astype(int) for c in SERVICE_COLS)
    df["n_services"] = n_services + (df["InternetService"] != "No").astype(int)
    df["contract_months"] = df["Contract"].map(CONTRACT_MONTHS)
    return df


def load_data(force_download: bool = False) -> pd.DataFrame:
    path = download_data(force=force_download)
    return clean(pd.read_csv(path))
