"""Cleaning, feature preparation, and train/test splitting."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DATA_PROCESSED,
    CLEAN_CSV_NAME,
    ID_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the Telco churn dataset.

    Steps
    -----
    1. Drop identifier column (not a predictive feature).
    2. Convert TotalCharges to numeric (blank strings become NaN).
    3. Drop rows with missing TotalCharges (new customers with tenure 0).
    4. Map Churn Yes/No to 1/0.
    5. Drop exact duplicate rows if any remain.
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty.")

    required = {TARGET_COLUMN, "TotalCharges", "tenure", "MonthlyCharges"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise KeyError(f"Missing required columns: {sorted(missing_cols)}")

    cleaned = df.copy()
    n_before = len(cleaned)

    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COLUMN])

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    n_missing_tc = int(cleaned["TotalCharges"].isna().sum())
    cleaned = cleaned.dropna(subset=["TotalCharges"]).reset_index(drop=True)

    cleaned[TARGET_COLUMN] = (
        cleaned[TARGET_COLUMN].astype(str).str.strip().str.title().map({"Yes": 1, "No": 0})
    )
    if cleaned[TARGET_COLUMN].isna().any():
        bad = cleaned[TARGET_COLUMN].isna().sum()
        raise ValueError(f"Unexpected Churn labels; {bad} values could not be mapped.")

    n_dupes = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    print(
        f"[preprocess] Cleaned {n_before:,} → {len(cleaned):,} rows "
        f"(dropped TotalCharges NaN={n_missing_tc}, duplicates={n_dupes})"
    )
    return cleaned


def save_cleaned(df: pd.DataFrame, path=None) -> None:
    """Persist the cleaned dataset for reproducibility."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = path or (DATA_PROCESSED / CLEAN_CSV_NAME)
    df.to_csv(out, index=False)
    print(f"[preprocess] Saved cleaned data → {out}")


def get_feature_lists(df: pd.DataFrame) -> Tuple[list, list]:
    """Return (numeric_features, categorical_features) excluding the target."""
    feature_df = df.drop(columns=[TARGET_COLUMN])
    numeric = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical = feature_df.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric, categorical


def build_preprocessor(
    numeric_features: list,
    categorical_features: list,
) -> ColumnTransformer:
    """
    Build a ColumnTransformer that scales numeric features and one-hot encodes
    categoricals. Fitted only on training data to avoid leakage.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate features (X) and target (y)."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def make_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split so class balance is preserved in both sets.
    """
    X, y = split_xy(df)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def class_balance(y: pd.Series) -> dict:
    """Return class counts and proportions for reporting."""
    counts = y.value_counts().to_dict()
    total = len(y)
    return {
        "counts": {int(k): int(v) for k, v in counts.items()},
        "proportions": {int(k): round(v / total, 4) for k, v in counts.items()},
        "churn_rate": round(float(y.mean()), 4),
    }
