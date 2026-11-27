# Testing & Reliability Notes

## Unseen / test data

The training pipeline uses a stratified 80/20 hold-out (`random_state=42`). All reported metrics in `outputs/run_metadata.json` are measured on the **test** portion only. Preprocessing (scaling, one-hot encoding) is fitted inside each Pipeline on **training data only** to avoid leakage.

## Edge cases tested (`tests/test_pipeline.py`)

| # | Case | Expected behaviour | Fix / handling |
|---|------|--------------------|----------------|
| 1 | Blank `TotalCharges` strings | Coerced to NaN and rows dropped | `pd.to_numeric(..., errors="coerce")` then `dropna` |
| 2 | Empty DataFrame | `ValueError` | Input check in `clean_data` |
| 3 | Missing required columns | `KeyError` listing columns | Explicit required-set check |
| 4 | Stratified split | Both classes present in train and test | `stratify=y` |
| 5 | Baseline fit/predict smoke | Predictions length matches test set | Pipeline API |

## Errors found during development

1. **TotalCharges object dtype** — blank strings broke numeric ops → coerce + drop.  
2. **Accuracy looked “good” while recall was weak** — switched emphasis to recall/F1 and `class_weight='balanced'` on LR/RF.  
3. **Fitting scaler on full data** — moved transforms into Pipeline steps so test data is never used for fit.

## How to re-run tests

```bash
pip install pytest
pytest -q
```
