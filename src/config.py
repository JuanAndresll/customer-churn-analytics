"""Rutas y parámetros globales del proyecto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
REP_DIR = OUT_DIR / "reports"
MODEL_DIR = OUT_DIR / "models"

# Dataset público de muestra de IBM (Telco Customer Churn), repositorio Apache-2.0.
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_FILE = RAW_DIR / "telco_churn.csv"

RANDOM_STATE = 42

for _d in (RAW_DIR, FIG_DIR, REP_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)
