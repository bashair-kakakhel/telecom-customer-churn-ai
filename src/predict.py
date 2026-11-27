"""Score new customer records with the saved churn model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import ID_COLUMN, MODELS_DIR, TARGET_COLUMN
from src.preprocess import clean_data


def load_model(path: Path | None = None):
    """Load the persisted best pipeline."""
    model_path = path or (MODELS_DIR / "best_churn_model.joblib")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def predict_dataframe(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """
    Return a copy of df with churn probability and predicted label columns.

    Accepts raw Telco-style rows (with or without Churn / customerID).
    """
    if df is None or df.empty:
        raise ValueError("Cannot predict on an empty DataFrame.")

    pipe = model or load_model()
    working = df.copy()

    # Preserve ID if present
    ids = working[ID_COLUMN] if ID_COLUMN in working.columns else None

    # Align to training schema: clean drops ID and may drop rows with bad TotalCharges
    has_target = TARGET_COLUMN in working.columns
    if not has_target:
        working[TARGET_COLUMN] = "No"  # placeholder so clean_data can run

    cleaned = clean_data(working)
    X = cleaned.drop(columns=[TARGET_COLUMN])

    proba = pipe.predict_proba(X)[:, 1]
    pred = pipe.predict(X)

    out = X.copy()
    out["churn_probability"] = proba.round(4)
    out["churn_prediction"] = pred
    if ids is not None and len(ids) == len(out):
        out.insert(0, ID_COLUMN, ids.values)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict telecom customer churn.")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a CSV with Telco-style customer features.",
    )
    parser.add_argument(
        "--output",
        default="outputs/predictions.csv",
        help="Where to write predictions.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    preds = predict_dataframe(df)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out_path, index=False)
    print(f"[predict] Wrote {len(preds):,} predictions → {out_path}")


if __name__ == "__main__":
    main()
