import pandas as pd

from src.ab_test import aa_false_positive_rate, required_sample_size
from src.data import clean


def _raw():
    return pd.DataFrame({
        "customerID": ["a", "b"],
        "TotalCharges": ["29.85", " "],
        "Churn": ["No", "Yes"],
        "SeniorCitizen": [0, 1],
        "Contract": ["Month-to-month", "Two year"],
        "InternetService": ["DSL", "No"],
        "PhoneService": ["Yes", "Yes"], "MultipleLines": ["No", "Yes"],
        "OnlineSecurity": ["Yes", "No internet service"], "OnlineBackup": ["No", "No internet service"],
        "DeviceProtection": ["No", "No internet service"], "TechSupport": ["No", "No internet service"],
        "StreamingTV": ["No", "No internet service"], "StreamingMovies": ["No", "No internet service"],
    })


def test_clean_handles_blank_total_charges_and_target():
    df = clean(_raw())
    assert df["TotalCharges"].tolist() == [29.85, 0.0]
    assert df["Churn"].tolist() == [0, 1]


def test_n_services_and_contract_months():
    df = clean(_raw())
    assert df["n_services"].tolist() == [3, 2]
    assert df["contract_months"].tolist() == [1, 24]


def test_sample_size_increases_with_smaller_effect():
    assert required_sample_size(0.5, 0.10) > required_sample_size(0.5, 0.30)


def test_aa_false_positive_rate_close_to_alpha():
    assert abs(aa_false_positive_rate(0.4, 500, sims=3000) - 0.05) < 0.02
