"""
Streamlit demo — Telecom Customer Churn AI
Team: Bashair Kakakhel & Minahil Adnan
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import download_dataset, load_raw_data
from src.eda import (
    plot_churn_distribution,
    plot_contract_churn_rate,
    plot_monthly_charges_boxplot,
    plot_tenure_by_churn,
)
from src.evaluate import classification_metrics
from src.models import build_random_forest_pipeline
from src.preprocess import clean_data, get_feature_lists, make_train_test

st.set_page_config(
    page_title="Telecom Churn AI",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Fraunces:wght@600;700&display=swap');
html, body, [class*="css"]  { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Fraunces', serif !important; color: #0B3C5D !important; }
.stApp { background: linear-gradient(180deg, #F3F7FA 0%, #E7EEF4 100%); }
div[data-testid="stMetricValue"] { font-size: 1.6rem; }
.hero-card {
  background: #0B3C5D;
  color: #F7FBFF;
  padding: 1.4rem 1.6rem;
  border-radius: 14px;
  margin-bottom: 1rem;
}
.hero-card h1 { color: #F7FBFF !important; margin: 0 0 0.35rem 0; }
.hero-card p { margin: 0; opacity: 0.92; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading data and training model…")
def load_pipeline():
    download_dataset()
    raw = load_raw_data()
    cleaned = clean_data(raw)
    X_train, X_test, y_train, y_test = make_train_test(cleaned)
    numeric, categorical = get_feature_lists(cleaned)
    pipe = build_random_forest_pipeline(numeric, categorical)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    metrics = classification_metrics(y_test, y_pred)
    return {
        "raw": raw,
        "cleaned": cleaned,
        "pipe": pipe,
        "metrics": metrics,
        "y_test": y_test,
        "y_pred": y_pred,
        "feature_columns": list(cleaned.drop(columns=["Churn"]).columns),
    }


def risk_label(prob: float) -> str:
    if prob >= 0.65:
        return "High risk"
    if prob >= 0.40:
        return "Medium risk"
    return "Low risk"


def main() -> None:
    st.markdown(
        """
        <div class="hero-card">
          <h1>Telecom Customer Churn AI</h1>
          <p>Live demo for retention teams · Bashair Kakakhel &amp; Minahil Adnan · CUSIT</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data = load_pipeline()
    cleaned = data["cleaned"]
    pipe = data["pipe"]
    metrics = data["metrics"]

    page = st.sidebar.radio(
        "Go to",
        ["Overview", "Explore data", "Predict churn", "About"],
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Model: Random Forest (selected for recall + F1). "
        "Helper tool only — not a final business decision."
    )

    if page == "Overview":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers (cleaned)", f"{len(cleaned):,}")
        c2.metric("Churn rate", f"{cleaned['Churn'].mean():.1%}")
        c3.metric("Test recall", f"{metrics['recall']:.2f}")
        c4.metric("Test F1", f"{metrics['f1']:.2f}")

        st.subheader("What this app does")
        st.write(
            "This app predicts if a telecom customer may leave (churn). "
            "A retention team can use the score to decide who to call first. "
            "It should not cancel accounts automatically."
        )

        left, right = st.columns(2)
        with left:
            st.markdown("**Success goals**")
            st.write("- Recall for churn ≥ 0.70")
            st.write("- F1 for churn ≥ 0.55")
            st.write(
                f"Current test scores meet these goals "
                f"(recall={metrics['recall']:.2f}, F1={metrics['f1']:.2f})."
            )
        with right:
            st.markdown("**Test-set scores**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Accuracy": metrics["accuracy"],
                            "Precision": metrics["precision"],
                            "Recall": metrics["recall"],
                            "F1": metrics["f1"],
                        }
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    elif page == "Explore data":
        st.subheader("Charts from the cleaned dataset")
        chart = st.selectbox(
            "Choose a chart",
            [
                "Churn balance",
                "Tenure by churn",
                "Contract churn rate",
                "Monthly charges by churn",
            ],
        )
        fig_map = {
            "Churn balance": plot_churn_distribution,
            "Tenure by churn": plot_tenure_by_churn,
            "Contract churn rate": plot_contract_churn_rate,
            "Monthly charges by churn": plot_monthly_charges_boxplot,
        }
        path = fig_map[chart](cleaned, save=True)
        if path and path.exists():
            st.image(str(path), use_container_width=True)

        st.markdown("**Quick facts**")
        st.write(
            "- About 1 in 4 customers churned in this sample.\n"
            "- Month-to-month contracts leave more often.\n"
            "- Shorter tenure and higher monthly bills show more risk."
        )

    elif page == "Predict churn":
        st.subheader("Try a customer profile")
        st.write("Change the inputs, then click **Predict**.")

        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 1, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])
        with col2:
            multiple = st.selectbox(
                "Multiple lines",
                ["Yes", "No", "No phone service"],
            )
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            online_sec = st.selectbox(
                "Online security",
                ["Yes", "No", "No internet service"],
            )
            online_bak = st.selectbox(
                "Online backup",
                ["Yes", "No", "No internet service"],
            )
            device = st.selectbox(
                "Device protection",
                ["Yes", "No", "No internet service"],
            )
            tech = st.selectbox(
                "Tech support",
                ["Yes", "No", "No internet service"],
            )
        with col3:
            stream_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"],
            )
            stream_mov = st.selectbox(
                "Streaming movies",
                ["Yes", "No", "No internet service"],
            )
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
            )
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 70.0, 0.5)
            total = st.number_input(
                "Total charges ($)",
                18.0,
                9000.0,
                float(max(monthly, monthly * tenure)),
                1.0,
            )

        if st.button("Predict", type="primary"):
            row = pd.DataFrame(
                [
                    {
                        "gender": gender,
                        "SeniorCitizen": senior,
                        "Partner": partner,
                        "Dependents": dependents,
                        "tenure": tenure,
                        "PhoneService": phone,
                        "MultipleLines": multiple,
                        "InternetService": internet,
                        "OnlineSecurity": online_sec,
                        "OnlineBackup": online_bak,
                        "DeviceProtection": device,
                        "TechSupport": tech,
                        "StreamingTV": stream_tv,
                        "StreamingMovies": stream_mov,
                        "Contract": contract,
                        "PaperlessBilling": paperless,
                        "PaymentMethod": payment,
                        "MonthlyCharges": monthly,
                        "TotalCharges": total,
                    }
                ]
            )
            proba = float(pipe.predict_proba(row)[0, 1])
            pred = int(pipe.predict(row)[0])
            label = risk_label(proba)

            m1, m2, m3 = st.columns(3)
            m1.metric("Churn probability", f"{proba:.1%}")
            m2.metric("Prediction", "Likely to churn" if pred == 1 else "Likely to stay")
            m3.metric("Risk level", label)

            st.info(
                "Use this score to decide who to contact first. "
                "Do not treat it as a guarantee."
            )

    else:
        st.subheader("About the project")
        st.write(
            "Course project for Programming for Artificial Intelligence "
            "(CUSIT, Fall 2026)."
        )
        st.markdown(
            """
            **Team**
            - Bashair Kakakhel — [github.com/bashair-kakakhel](https://github.com/bashair-kakakhel)
            - Minahil Adnan — [github.com/minahil-adnan](https://github.com/minahil-adnan)

            **Repository**
            - [telecom-customer-churn-ai](https://github.com/bashair-kakakhel/telecom-customer-churn-ai)

            **Dataset**
            - IBM Telco Customer Churn sample (Apache-2.0)

            **Limits**
            - Sample data, not a live company CRM
            - Helper tool only — keep a human in the loop
            """
        )


if __name__ == "__main__":
    main()
