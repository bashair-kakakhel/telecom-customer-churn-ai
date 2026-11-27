"""Project configuration: paths, dataset metadata, and experiment settings."""

from pathlib import Path

# Repository root (parent of src/)
ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
MODELS_DIR = OUTPUTS / "models"
REPORTS = ROOT / "reports"

RAW_CSV_NAME = "Telco-Customer-Churn.csv"
CLEAN_CSV_NAME = "telco_clean.csv"

# IBM sample Telco Customer Churn dataset (Apache-2.0, fictional customers)
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATASET_SOURCE = (
    "IBM Sample Datasets / IBM telco-customer-churn-on-icp4d "
    "(https://github.com/IBM/telco-customer-churn-on-icp4d)"
)
DATASET_LICENSE = "Apache License 2.0"
DATASET_ACCESS_DATE = "2026-11-27"

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Stakeholder success criteria (classification)
# Primary: recall for churners (catch customers likely to leave)
# Secondary: F1-score balance for actionable retention outreach
SUCCESS_RECALL_MIN = 0.70
SUCCESS_F1_MIN = 0.55
