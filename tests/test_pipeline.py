"""Unit and edge-case tests for the churn workflow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import clean_data, make_train_test, class_balance
from src.evaluate import classification_metrics, meets_success_criteria
from src.models import build_baseline_pipeline
from src.preprocess import get_feature_lists


def _sample_frame(n: int = 40) -> pd.DataFrame:
    """Minimal Telco-like frame for offline tests (no network)."""
    rng = np.random.default_rng(0)
    contracts = ["Month-to-month", "One year", "Two year"]
    return pd.DataFrame(
        {
            "customerID": [f"C{i:04d}" for i in range(n)],
            "gender": rng.choice(["Male", "Female"], n),
            "SeniorCitizen": rng.integers(0, 2, n),
            "Partner": rng.choice(["Yes", "No"], n),
            "Dependents": rng.choice(["Yes", "No"], n),
            "tenure": rng.integers(1, 72, n),
            "PhoneService": rng.choice(["Yes", "No"], n),
            "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
            "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
            "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
            "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
            "Contract": rng.choice(contracts, n),
            "PaperlessBilling": rng.choice(["Yes", "No"], n),
            "PaymentMethod": rng.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                n,
            ),
            "MonthlyCharges": rng.uniform(20, 120, n).round(2),
            "TotalCharges": rng.uniform(20, 8000, n).round(2).astype(str),
            "Churn": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        }
    )


def test_clean_maps_churn_and_drops_id():
    df = _sample_frame()
    cleaned = clean_data(df)
    assert "customerID" not in cleaned.columns
    assert set(cleaned["Churn"].unique()).issubset({0, 1})
    assert cleaned["TotalCharges"].dtype.kind in "fi"


def test_clean_handles_blank_total_charges():
    """Edge case 1: blank TotalCharges strings become NaN and are dropped."""
    df = _sample_frame(10)
    df.loc[0:2, "TotalCharges"] = " "
    cleaned = clean_data(df)
    assert len(cleaned) == 7
    assert cleaned["TotalCharges"].isna().sum() == 0


def test_clean_rejects_empty_frame():
    """Edge case 2: empty input raises ValueError."""
    with pytest.raises(ValueError):
        clean_data(pd.DataFrame())


def test_clean_rejects_missing_columns():
    """Edge case 3: missing required columns raise KeyError."""
    with pytest.raises(KeyError):
        clean_data(pd.DataFrame({"tenure": [1, 2]}))


def test_stratified_split_preserves_both_classes():
    df = clean_data(_sample_frame(80))
    X_train, X_test, y_train, y_test = make_train_test(df)
    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}
    assert len(X_train) + len(X_test) == len(df)


def test_baseline_pipeline_fits_and_predicts():
    cleaned = clean_data(_sample_frame(80))
    X_train, X_test, y_train, y_test = make_train_test(cleaned)
    numeric, categorical = get_feature_lists(cleaned)
    pipe = build_baseline_pipeline(numeric, categorical)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert len(preds) == len(y_test)
    metrics = classification_metrics(y_test, preds)
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_metrics_and_success_helpers():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    m = classification_metrics(y_true, y_pred)
    assert "f1" in m and "recall" in m
    flags = meets_success_criteria(m)
    assert "both_ok" in flags


def test_class_balance_keys():
    y = pd.Series([0, 0, 1, 1, 0])
    bal = class_balance(y)
    assert bal["counts"][0] == 3
    assert bal["churn_rate"] == 0.4
