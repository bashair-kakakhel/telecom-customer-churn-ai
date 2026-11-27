# Project Log / Meeting Record

**Team:** Bashair Kakakhel, Minahil Adnan

| Date | Milestone | Decisions / work done | Next actions |
|------|-----------|----------------------|--------------|
| Week 1–2 | M1 Proposal | Selected Retail & Business — telecom churn; defined recall ≥ 0.70 and F1 ≥ 0.55 | Draft proposal; assign roles |
| Week 3–4 | M2 Dataset audit | Compared IBM Telco vs UCI Bank Marketing; selected IBM Apache-2.0 sample | Complete data dictionary |
| Week 5–6 | M3 Repo setup | Created `src/` package, Gitignore, requirements, data loader | Each member commit to shared repo |
| Week 7–8 | M4 Cleaning & EDA | Implemented cleaning; ≥4 Matplotlib figures with interpretations | Freeze cleaned pipeline |
| Week 9–10 | M5 Baseline | Logistic Regression + stratified split; initial metrics | Document Exp A |
| Week 11–12 | M6 Improvement | Random Forest + Gradient Boosting; compare F1/recall | Select final model |
| Week 13–14 | M7 Testing & docs | Edge-case tests, README, reproducible `python -m src.train` | Polish report appendices |
| Week 15–18 | M8 Defence | Final report, slides, demo, contribution matrix | Individual viva prep |

## Issues / tasks (lightweight tracker)

1. Download reliability if GitHub raw URL blocked — fallback: place CSV in `data/raw/`.  
2. Class imbalance — use `class_weight='balanced'` on baseline/RF; emphasise recall.  
3. Blank `TotalCharges` — coerce to numeric and drop NaNs.  
4. Demo path — train once, then `python -m src.predict --input ...`.
