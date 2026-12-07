"""Shared project paths, feature lists, and reproducible analysis settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "bank-additional-full.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"
RANDOM_STATE = 42  # Fixed seed keeps the stratified split reproducible.
TEST_SIZE = 0.20  # One fifth of observations are reserved for evaluation.
TARGET = "subscribed"
DURATION = "duration"
VIF_THRESHOLD = 10  # Rule of thumb: above 10 indicates substantial predictor overlap.
STANDARD_DEVIATIONS_DDOF = 1  # Match pandas sample standard deviation for z-scores.
WILSON_Z = 1.96  # Normal quantile used for the familiar approximate 95% interval.
CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
BASE_NUMERIC_FEATURES = [
    "age",
    "campaign",
    "previous",
    "pdays",
    "previously_contacted",
]
MACRO_CANDIDATES = [
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
COST_PER_CALL = 1.0  # Scenario assumption: each call has equal illustrative cost.
MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MAX_ITERATIONS = 200  # Iteration cap used by the logistic optimizer.
ROBUST_COVARIANCE_TYPE = "HC1"  # Heteroskedasticity-robust standard errors.
