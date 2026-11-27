# Technical Report — Telecom Customer Churn Prediction

**Programming for Artificial Intelligence | Fall 2026 | CUSIT**  
**Team:** Bashair Kakakhel, Minahil Adnan  
*(Figures live in `outputs/figures/`. Full Word version: `submission/03_Technical_Report.docx`.)*

## 1. Executive summary

This project builds a reproducible Python/scikit-learn workflow that predicts whether a telecom customer is likely to churn. Using the public IBM Telco Customer Churn sample, we clean and audit the data, run exploratory analysis, and compare three supervised experiments (logistic regression baseline, random forest, gradient boosting). The stakeholder recommendation is to use the best model as a **prioritisation aid** for retention outreach—not as an automated decision system.

## 2. Problem, stakeholder, objectives, success criteria

- **Stakeholder:** telecom CRM / retention team.  
- **Problem:** scarce outreach budget; need ranked churn risk.  
- **Objective:** binary classification of `Churn` with transparent metrics.  
- **Success criteria:** recall ≥ 0.70 and F1 ≥ 0.55 on the churn class (held-out test set).

## 3. Related work / background

Summarise at least five credible sources (dataset docs, churn literature, scikit-learn metrics guidance, CRM cost of false negatives, prior Telco churn analyses). Gap: classroom work often optimises accuracy only; we prioritise recall/F1 and document limits.

## 4. Dataset

See `docs/dataset_audit.md` for source, licence, dictionary, quality, privacy, and limitations. Cleaning is reproducible via `src/preprocess.py`.

## 5. Methodology

1. Load raw CSV (`src/data_loader.py`).  
2. Clean: parse `TotalCharges`, drop ID, map target, drop NaNs/duplicates.  
3. EDA: five visualisations (`src/eda.py`) with interpretations.  
4. Stratified 80/20 train/test split; scaling + one-hot encoding **inside** a Pipeline fitted on train only (no leakage).  
5. Models: Logistic Regression, Random Forest, Gradient Boosting (`src/models.py`).  
6. Metrics: accuracy, precision, recall, F1, confusion matrix; primary metric = recall, secondary = F1.

## 6. System / workflow design

```
data/raw → clean → EDA figures → train/test → experiments → best model → predict
```

Libraries: pandas, NumPy, Matplotlib, seaborn, scikit-learn, joblib. Git: shared repo, feature commits, README, tests.

## 7. Experiments

| ID | Description |
|----|-------------|
| A | Baseline logistic regression (`class_weight='balanced'`) |
| B | Random forest alternative |
| C | Gradient boosting (accuracy-oriented alternative) |

Latest local run (`outputs/experiment_comparison.csv`):

| Experiment | Accuracy | Precision | Recall | F1 | Success (recall≥0.70 & F1≥0.55) |
|------------|----------|-----------|--------|-----|----------------------------------|
| B Random Forest | 0.760 | 0.534 | **0.747** | **0.623** | Yes |
| A Logistic Regression | 0.744 | 0.511 | 0.776 | 0.616 | Yes |
| C Gradient Boosting | **0.806** | 0.673 | 0.520 | 0.587 | No (recall below threshold) |

**Selected model: Random Forest** — best F1 with strong recall. Gradient Boosting’s higher accuracy hides weaker churn detection, which is the wrong trade-off for retention outreach.

## 8. Results and discussion

- False negatives (missed churners) cost more than false positives (extra retention calls).  
- Stakeholder value: ranked outreach list from `python -m src.predict`.  
- Limitations: fictional sample, static features, possible bias via demographics.  
- Fairness: do not use gender/senior status for discriminatory offers; audit subgroup errors before any pilot.  
- Risks: concept drift; never claim deployment-ready.

## 9. Conclusion and future work

Achieved a complete, reproducible churn classification workflow with documented experiments. Future: temporal features, cost-sensitive thresholds, uplift modelling, and validation on the organisation’s own anonymised CRM extract.

## 10. References & appendices

- IBM telco-customer-churn-on-icp4d (Apache-2.0).  
- Scikit-learn documentation.  
- Repository link, contribution matrix (`docs/contribution_matrix.md`), project log, figure appendix.
