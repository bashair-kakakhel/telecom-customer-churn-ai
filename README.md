# Telecom Customer Churn AI

Machine learning project that predicts telecom customer churn to help retention teams prioritise outreach. Built for the CUSIT *Programming for Artificial Intelligence* major team assignment (design → build → evaluate → defend).

**Domain:** Retail & Business  
**Task:** Binary classification (`Churn` Yes/No)  
**Stack:** Python, pandas, NumPy, Matplotlib, scikit-learn  

## Repository

| Field | Value |
|-------|--------|
| **GitHub** | https://github.com/bashair-kakakhel/telecom-customer-churn-ai |
| **Owner** | [bashair-kakakhel](https://github.com/bashair-kakakhel) |
| **Contributors** | [Bashair Kakakhel](https://github.com/bashair-kakakhel), [Minahil Adnan](https://github.com/minahil-adnan) |
| **Description** | Predict telecom customer churn with a reproducible Python/scikit-learn workflow—EDA, baseline vs improved models, experiments, and stakeholder-ready recommendations for retention teams. |
| **Topics** | `machine-learning`, `customer-churn`, `scikit-learn`, `pandas`, `eda`, `telecom`, `classification` |

## Problem snapshot

| Item | Detail |
|------|--------|
| Stakeholder | Telecom CRM / retention team |
| Target | `Churn` (1 = left, 0 = stayed) |
| Success criteria | Churn **recall ≥ 0.70**, **F1 ≥ 0.55** on held-out test data |
| Dataset | IBM Telco Customer Churn sample (Apache-2.0) |

## Project structure

```
├── data/
│   ├── raw/                 # downloaded CSV (gitignored)
│   └── processed/           # cleaned CSV (generated)
├── docs/                    # proposal, audit, log, report draft, slides outline
├── notebooks/               # exploratory notebook
├── outputs/
│   ├── figures/             # EDA + confusion matrices
│   └── models/              # best_churn_model.joblib
├── src/                     # reusable Python package
├── tests/                   # edge-case and unit tests
├── requirements.txt
└── README.md
```

## Setup

```bash
# Python 3.10+ recommended
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the full pipeline

```bash
# Downloads data (if needed), cleans, EDA plots, trains 3 models, saves best
python -m src.train

# Optional: score a CSV of customer rows
python -m src.predict --input data/raw/Telco-Customer-Churn.csv --output outputs/predictions.csv

# Tests (edge cases + smoke training on synthetic rows)
pip install pytest
pytest -q
```

## Live Streamlit demo

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Deployed app (Streamlit Community Cloud): connect this GitHub repo and set the main file to `streamlit_app.py`.

## Experiments

| Experiment | Model | Purpose |
|------------|-------|---------|
| A | Logistic Regression (`class_weight='balanced'`) | Baseline |
| B | Random Forest (`class_weight='balanced'`) | Alternative non-linear model |
| C | Gradient Boosting | Accuracy-oriented alternative |

The pipeline **selects the best model by churn F1, then recall** (not raw accuracy). After a full run, see `outputs/experiment_comparison.csv` and `outputs/run_metadata.json`.

Primary metric for the retention use case: **recall** on the churn class (catch customers who may leave). Secondary: **F1**.

## Documentation map

| Deliverable | Path |
|-------------|------|
| Proposal | `docs/proposal.md` |
| Dataset audit & dictionary | `docs/dataset_audit.md` |
| Technical report draft | `docs/technical_report.md` |
| Contribution matrix | `docs/contribution_matrix.md` |
| Project / meeting log | `docs/project_log.md` |
| Presentation outline | `docs/presentation_outline.md` |

## Stakeholder recommendation (short)

Use the model to **rank customers for retention contact**. Do **not** auto-cancel accounts, deny service, or present outputs as certainty. Validate on the organisation’s own anonymised data before any pilot.

## Team / contributors

- **Bashair Kakakhel** — [bashair-kakakhel](https://github.com/bashair-kakakhel)
- **Minahil Adnan** — [minahil-adnan](https://github.com/minahil-adnan)
- Contribution details: `docs/contribution_matrix.md`

## Licence / data ethics

Code in this repository is for coursework. The IBM sample dataset is under **Apache License 2.0** and contains fictional customers. Do not upload real customer PII.
