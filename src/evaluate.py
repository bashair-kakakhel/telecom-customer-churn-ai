"""Model evaluation metrics, comparison tables, and confusion-matrix plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for scripts / CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)

from src.config import FIGURES, SUCCESS_F1_MIN, SUCCESS_RECALL_MIN


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute standard classification metrics (positive class = churn)."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def meets_success_criteria(metrics: dict[str, float]) -> dict[str, bool]:
    """Check stakeholder success thresholds (recall + F1 on churn class)."""
    return {
        "recall_ok": metrics["recall"] >= SUCCESS_RECALL_MIN,
        "f1_ok": metrics["f1"] >= SUCCESS_F1_MIN,
        "both_ok": (
            metrics["recall"] >= SUCCESS_RECALL_MIN and metrics["f1"] >= SUCCESS_F1_MIN
        ),
    }


def plot_confusion_matrix(
    y_true,
    y_pred,
    title: str,
    filename: str,
) -> Path:
    """Save a confusion-matrix figure."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    path = FIGURES / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[evaluate] Saved {path.name}")
    return path


def compare_experiments(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a comparison table from experiment result dicts."""
    rows = []
    for r in results:
        row = {"experiment": r["name"], "model": r["model"]}
        row.update(r["metrics"])
        row["recall_ok"] = r["success"]["recall_ok"]
        row["f1_ok"] = r["success"]["f1_ok"]
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.sort_values("f1", ascending=False).reset_index(drop=True)


def print_report(y_true, y_pred, label: str) -> None:
    """Print a readable classification report."""
    print(f"\n=== {label} ===")
    print(classification_report(y_true, y_pred, target_names=["No Churn", "Churn"]))


def select_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Select the final model.

    Primary ranking key: F1 on churn class.
    Tie-break: recall (prefer catching more churners for retention).
    """
    if not results:
        raise ValueError("No experiment results to select from.")
    ranked = sorted(
        results,
        key=lambda r: (r["metrics"]["f1"], r["metrics"]["recall"]),
        reverse=True,
    )
    best = ranked[0]
    print(
        f"[evaluate] Selected '{best['name']}' "
        f"(F1={best['metrics']['f1']}, recall={best['metrics']['recall']})"
    )
    return best
