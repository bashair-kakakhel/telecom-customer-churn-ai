"""Exploratory data analysis and Matplotlib visualisations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for scripts / CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES, TARGET_COLUMN


def ensure_figure_dir() -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES


def plot_churn_distribution(df: pd.DataFrame, save: bool = True) -> Path | None:
    """Figure 1 — Class balance of the churn target."""
    ensure_figure_dir()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["No Churn (0)", "Churn (1)"]
    colors = ["#2A6F97", "#C1121F"]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55)
    ax.set_ylabel("Number of customers")
    ax.set_title("Churn Class Distribution")
    for bar, n in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 40,
            f"{n:,} ({n / len(df):.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    path = FIGURES / "01_churn_distribution.png"
    if save:
        fig.savefig(path, dpi=150)
        print(f"[eda] Saved {path.name}")
    plt.close(fig)
    return path if save else None


def plot_tenure_by_churn(df: pd.DataFrame, save: bool = True) -> Path | None:
    """Figure 2 — Tenure distribution split by churn outcome."""
    ensure_figure_dir()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, color, name in [(0, "#2A6F97", "No Churn"), (1, "#C1121F", "Churn")]:
        subset = df.loc[df[TARGET_COLUMN] == label, "tenure"]
        ax.hist(subset, bins=20, alpha=0.55, label=name, color=color, edgecolor="white")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Customer count")
    ax.set_title("Customer Tenure by Churn Outcome")
    ax.legend()
    fig.tight_layout()
    path = FIGURES / "02_tenure_by_churn.png"
    if save:
        fig.savefig(path, dpi=150)
        print(f"[eda] Saved {path.name}")
    plt.close(fig)
    return path if save else None


def plot_contract_churn_rate(df: pd.DataFrame, save: bool = True) -> Path | None:
    """Figure 3 — Churn rate by contract type."""
    ensure_figure_dir()
    rates = (
        df.groupby("Contract")[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=False)
        .mul(100)
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(rates.index.astype(str), rates.values, color="#E09F3E", width=0.55)
    ax.set_ylabel("Churn rate (%)")
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylim(0, max(rates.values) * 1.25)
    for bar, val in zip(bars, rates.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val:.1f}%",
            ha="center",
            fontsize=10,
        )
    fig.tight_layout()
    path = FIGURES / "03_contract_churn_rate.png"
    if save:
        fig.savefig(path, dpi=150)
        print(f"[eda] Saved {path.name}")
    plt.close(fig)
    return path if save else None


def plot_monthly_charges_boxplot(df: pd.DataFrame, save: bool = True) -> Path | None:
    """Figure 4 — Monthly charges distribution by churn."""
    ensure_figure_dir()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_df = df.copy()
    plot_df["ChurnLabel"] = plot_df[TARGET_COLUMN].map({0: "No Churn", 1: "Churn"})
    sns.boxplot(
        data=plot_df,
        x="ChurnLabel",
        y="MonthlyCharges",
        hue="ChurnLabel",
        palette={"No Churn": "#2A6F97", "Churn": "#C1121F"},
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Monthly charges ($)")
    ax.set_title("Monthly Charges by Churn Outcome")
    fig.tight_layout()
    path = FIGURES / "04_monthly_charges_boxplot.png"
    if save:
        fig.savefig(path, dpi=150)
        print(f"[eda] Saved {path.name}")
    plt.close(fig)
    return path if save else None


def plot_correlation_heatmap(df: pd.DataFrame, save: bool = True) -> Path | None:
    """Bonus figure — numeric feature correlations including target."""
    ensure_figure_dir()
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Numeric Feature Correlation Heatmap")
    fig.tight_layout()
    path = FIGURES / "05_correlation_heatmap.png"
    if save:
        fig.savefig(path, dpi=150)
        print(f"[eda] Saved {path.name}")
    plt.close(fig)
    return path if save else None


def run_eda(df: pd.DataFrame) -> dict:
    """
    Run the full EDA suite and return short interpretations for the report.
    """
    paths = {
        "churn_distribution": plot_churn_distribution(df),
        "tenure_by_churn": plot_tenure_by_churn(df),
        "contract_churn_rate": plot_contract_churn_rate(df),
        "monthly_charges": plot_monthly_charges_boxplot(df),
        "correlation": plot_correlation_heatmap(df),
    }

    churn_rate = float(df[TARGET_COLUMN].mean())
    interpretations = {
        "fig1": (
            f"About {churn_rate:.1%} of customers churned. The class imbalance "
            "means accuracy alone is misleading; recall and F1 for the churn "
            "class matter more for retention outreach."
        ),
        "fig2": (
            "Customers who churn tend to have shorter tenure. Recent customers "
            "are a priority segment for early intervention."
        ),
        "fig3": (
            "Month-to-month contracts show the highest churn rate. Longer "
            "contracts are associated with stronger retention."
        ),
        "fig4": (
            "Churners generally pay higher monthly charges. High-value, "
            "at-risk accounts should be prioritised for retention offers."
        ),
        "fig5": (
            "Tenure and TotalCharges are strongly correlated (expected). "
            "MonthlyCharges and tenure show moderate association with churn."
        ),
    }
    print("[eda] Completed 5 visualisations with interpretations.")
    return {"paths": paths, "interpretations": interpretations}
