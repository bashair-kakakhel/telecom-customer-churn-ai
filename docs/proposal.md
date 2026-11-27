# Project Proposal — Telecom Customer Churn Prediction

**Course:** Programming for Artificial Intelligence | Fall 2026  
**Institution:** City University of Science & Information Technology (CUSIT)  
**Domain:** Retail & Business  

**Team:** Bashair Kakakhel ([bashair-kakakhel](https://github.com/bashair-kakakhel)), Minahil Adnan ([minahil-adnan](https://github.com/minahil-adnan))

## Stakeholder

A fictional telecom service provider’s **Customer Retention / CRM team**. The team must decide which customers to contact with retention offers before they cancel service.

## Real-world problem

Customer acquisition costs more than retention. Month-to-month subscribers and high-bill customers leave frequently, but the organisation lacks a data-driven ranking of who is most likely to churn. Manual rules (e.g. “contact everyone on month-to-month”) waste outreach budget and miss high-value risks.

## Intended use

A **decision-support** ranking of customers by predicted churn risk. Agents use the list to prioritise retention calls and offers.  

**Must not be used as:** an automated account cancellation trigger, a credit decision, or a guarantee that a customer will leave.

## Target variable

`Churn` — binary classification (`Yes` / `No` → 1 / 0): whether the customer left within the observation window in the IBM sample dataset.

## Proposed input features

| Group | Features |
|-------|----------|
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure, Contract, PaperlessBilling, PaymentMethod |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Billing | MonthlyCharges, TotalCharges |

`customerID` is an identifier only and is excluded from modelling.

## Measurable success criteria

1. **Recall (churn class) ≥ 0.70** on a held-out test set — prioritise catching customers who actually leave.  
2. **F1-score (churn class) ≥ 0.55** — keep outreach volume practical while balancing precision.

## Background sources (minimum five)

1. IBM Sample Telco Customer Churn dataset documentation / GitHub repository.  
2. UCI / public churn modelling literature on contract type and tenure as predictors.  
3. Scikit-learn user guide — classification metrics and pipelines.  
4. Industry CRM practice: cost of false negatives vs false positives in retention.  
5. Academic / tutorial analyses of the IBM Telco churn dataset (feature importance of Contract, tenure, MonthlyCharges).

## Gap addressed

Many classroom demos stop at accuracy. This project emphasises **stakeholder-relevant metrics**, a full audit of public data, reproducible Git workflow, and explicit **limitations / fairness** before any deployment discussion.
