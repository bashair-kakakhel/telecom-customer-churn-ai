# Dataset Audit & Data Dictionary

**Team:** Bashair Kakakhel, Minahil Adnan

## Source & licence

| Field | Detail |
|-------|--------|
| Dataset | IBM Telco Customer Churn (sample / fictional customers) |
| Source | https://github.com/IBM/telco-customer-churn-on-icp4d |
| Direct CSV | `data/Telco-Customer-Churn.csv` in that repository |
| Licence | Apache License 2.0 |
| Access date | 2026-11-27 |
| Download | `python -m src.data_loader` → `data/raw/Telco-Customer-Churn.csv` |

**Privacy:** Records are fictional sample customers; no real PII. `customerID` is a synthetic key and is dropped before modelling.

## Dataset comparison (before selection)

| Candidate | Domain fit | Licence / access | Notes | Decision |
|-----------|------------|------------------|-------|----------|
| IBM Telco Customer Churn | Retail churn — strong | Apache-2.0, public GitHub | 7k rows, clear target, widely documented | **Selected** |
| UCI Bank Marketing | Business — deposit uptake | Public UCI | Different prediction task (campaign response) | Rejected — weaker retention stakeholder story |
| Kaggle “Telecom Churn” variants | Similar | Mixed / login required | Often duplicates of IBM data with unclear licence | Rejected — prefer clear IBM provenance |

## Shape & quality (raw)

| Check | Finding |
|-------|---------|
| Rows | 7,043 |
| Columns | 21 |
| Duplicates | Typically 0 exact full-row duplicates |
| Missing values | `TotalCharges` has blank strings for tenure = 0 (~11 rows); converted to NaN and dropped |
| Class balance | ~26.5% churn / ~73.5% no churn — moderate imbalance |
| Leakage risk | `customerID` removed; no post-churn outcome fields beyond the label |

## Data dictionary

| Column | Type | Description |
|--------|------|-------------|
| customerID | ID | Synthetic customer key (not used as a feature) |
| gender | categorical | Male / Female |
| SeniorCitizen | numeric (0/1) | 1 if senior citizen |
| Partner | categorical | Yes / No |
| Dependents | categorical | Yes / No |
| tenure | numeric | Months with the company |
| PhoneService | categorical | Yes / No |
| MultipleLines | categorical | Yes / No / No phone service |
| InternetService | categorical | DSL / Fiber optic / No |
| OnlineSecurity | categorical | Yes / No / No internet service |
| OnlineBackup | categorical | Yes / No / No internet service |
| DeviceProtection | categorical | Yes / No / No internet service |
| TechSupport | categorical | Yes / No / No internet service |
| StreamingTV | categorical | Yes / No / No internet service |
| StreamingMovies | categorical | Yes / No / No internet service |
| Contract | categorical | Month-to-month / One year / Two year |
| PaperlessBilling | categorical | Yes / No |
| PaymentMethod | categorical | Electronic check, Mailed check, Bank/Credit automatic |
| MonthlyCharges | numeric | Current monthly bill |
| TotalCharges | numeric (parsed) | Lifetime charges; blanks cleaned |
| Churn | target | Yes / No → modelled as 1 / 0 |

## Limitations & bias

- Fictional sample — not the team’s live production CRM extract.  
- Static snapshot — no behavioural time series or call-centre notes.  
- Possible historical bias if outreach historically targeted certain groups.  
- Gender and SeniorCitizen exist; models must not be used for discriminatory offers.  
- Class imbalance can inflate accuracy; report recall / F1 for churn.

## Cleaning pipeline (reproducible)

Implemented in `src/preprocess.py::clean_data` and executed by `python -m src.train`. Cleaned CSV written to `data/processed/telco_clean.csv` (generated locally; not required in git).
