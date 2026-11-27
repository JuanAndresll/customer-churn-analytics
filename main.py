"""Orquestador: python main.py [--steps segmentation deepening churn ab]"""
import argparse

from src.ab_test import run_ab_test
from src.churn import run_churn
from src.data import load_data
from src.deepening import run_deepening
from src.segmentation import run_segmentation

ALL = ["segmentation", "deepening", "churn", "ab"]


def main():
    ap = argparse.ArgumentParser(description="Customer analytics: segmentación, churn y A/B testing")
    ap.add_argument("--steps", nargs="+", choices=ALL, default=ALL)
    ap.add_argument("--refresh", action="store_true", help="Vuelve a descargar el dataset")
    ap.add_argument("--top-pct", type=float, default=0.30, help="Fracción de clientes de mayor riesgo a intervenir")
    ap.add_argument("--save-rate", type=float, default=0.15, help="Efecto simulado de la campaña")
    args = ap.parse_args()

    df = load_data(force_download=args.refresh)
    print(f"Dataset: {df.shape[0]} clientes | churn global = {df['Churn'].mean():.3f}\n")

    if "segmentation" in args.steps:
        run_segmentation(df)
    if "deepening" in args.steps:
        run_deepening(df)

    scored = None
    if "churn" in args.steps or "ab" in args.steps:
        scored = run_churn(df)
    if "ab" in args.steps:
        run_ab_test(scored, top_pct=args.top_pct, save_rate=args.save_rate)


if __name__ == "__main__":
    main()
