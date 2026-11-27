"""
End-to-end training pipeline.

Runs three documented experiments:
  A) Baseline Logistic Regression
  B) Random Forest (alternative model / feature-same preprocessing)
  C) Gradient Boosting (improved model)

Usage
-----
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELS_DIR, OUTPUTS, RANDOM_STATE
from src.data_loader import download_dataset, load_raw_data, dataset_summary
from src.eda import run_eda
from src.evaluate import (
    classification_metrics,
    compare_experiments,
    meets_success_criteria,
    plot_confusion_matrix,
    print_report,
    select_best_model,
)
from src.models import MODEL_BUILDERS
from src.preprocess import (
    class_balance,
    clean_data,
    get_feature_lists,
    make_train_test,
    save_cleaned,
)


def run_experiment(
    name: str,
    builder_key: str,
    X_train,
    X_test,
    y_train,
    y_test,
    numeric_features: list,
    categorical_features: list,
) -> dict:
    """Fit one model pipeline and evaluate on the held-out test set."""
    builder = MODEL_BUILDERS[builder_key]
    pipeline = builder(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    metrics = classification_metrics(y_test, y_pred)
    success = meets_success_criteria(metrics)
    print_report(y_test, y_pred, name)
    cm_path = plot_confusion_matrix(
        y_test,
        y_pred,
        title=f"Confusion Matrix — {name}",
        filename=f"cm_{builder_key}.png",
    )
    return {
        "name": name,
        "model": builder_key,
        "pipeline": pipeline,
        "metrics": metrics,
        "success": success,
        "confusion_matrix_path": str(cm_path),
        "y_pred": y_pred,
    }


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("TELECOM CUSTOMER CHURN — TRAINING PIPELINE")
    print("=" * 60)

    # --- Data ---
    download_dataset()
    raw = load_raw_data()
    summary = dataset_summary(raw)
    print("[audit]", {k: summary[k] for k in ("rows", "columns", "duplicate_rows")})

    cleaned = clean_data(raw)
    save_cleaned(cleaned)
    balance = class_balance(cleaned["Churn"])
    print("[balance]", balance)

    # --- EDA ---
    eda_info = run_eda(cleaned)

    # --- Split (after cleaning; preprocessor fitted inside each pipeline on train only) ---
    X_train, X_test, y_train, y_test = make_train_test(cleaned)
    numeric_features, categorical_features = get_feature_lists(cleaned)
    print(
        f"[split] train={len(X_train):,} test={len(X_test):,} | "
        f"numeric={len(numeric_features)} categorical={len(categorical_features)}"
    )

    # --- Experiments ---
    experiments = [
        ("Exp A — Baseline Logistic Regression", "baseline_logistic"),
        ("Exp B — Random Forest", "random_forest"),
        ("Exp C — Improved Gradient Boosting", "improved_gbm"),
    ]

    results = []
    for name, key in experiments:
        print("\n" + "-" * 60)
        print(f"Running {name}")
        results.append(
            run_experiment(
                name,
                key,
                X_train,
                X_test,
                y_train,
                y_test,
                numeric_features,
                categorical_features,
            )
        )

    comparison = compare_experiments(results)
    print("\n=== Experiment Comparison (sorted by F1) ===")
    print(comparison.to_string(index=False))

    comparison_path = OUTPUTS / "experiment_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"[train] Wrote {comparison_path}")

    best = select_best_model(results)
    model_path = MODELS_DIR / "best_churn_model.joblib"
    joblib.dump(best["pipeline"], model_path)
    print(f"[train] Saved best model → {model_path}")

    # Persist run metadata for the report / viva
    meta = {
        "random_state": RANDOM_STATE,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "class_balance": balance,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "experiments": [
            {
                "name": r["name"],
                "model": r["model"],
                "metrics": r["metrics"],
                "success": r["success"],
            }
            for r in results
        ],
        "selected_model": best["model"],
        "selected_metrics": best["metrics"],
        "eda_interpretations": eda_info["interpretations"],
        "primary_metric_rationale": (
            "Recall on the churn class is primary because missing a churner "
            "(false negative) costs more than contacting a loyal customer. "
            "F1 is the secondary balance metric for practical outreach volume."
        ),
    }
    meta_path = OUTPUTS / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[train] Wrote {meta_path}")
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
