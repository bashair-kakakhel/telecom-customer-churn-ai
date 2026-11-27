"""Baseline and improved scikit-learn model builders."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.preprocess import build_preprocessor


def build_baseline_pipeline(numeric_features: list, categorical_features: list) -> Pipeline:
    """
    Experiment A — Baseline: Logistic Regression with class_weight='balanced'.

    Simple, interpretable starting point for binary churn classification.
    """
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocessor), ("model", clf)])


def build_random_forest_pipeline(
    numeric_features: list,
    categorical_features: list,
) -> Pipeline:
    """
    Experiment B — Alternative: Random Forest with class_weight='balanced'.

    Captures non-linear interactions without heavy tuning.
    """
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", clf)])


def build_improved_pipeline(
    numeric_features: list,
    categorical_features: list,
) -> Pipeline:
    """
    Experiment C — Gradient Boosting alternative (accuracy-oriented).

    Compared against A/B using stakeholder metrics (recall, F1). Higher
    accuracy does not automatically win if churn recall drops.
    """
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    clf = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=3,
        subsample=0.9,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocessor), ("model", clf)])


MODEL_BUILDERS = {
    "baseline_logistic": build_baseline_pipeline,
    "random_forest": build_random_forest_pipeline,
    "improved_gbm": build_improved_pipeline,
}
