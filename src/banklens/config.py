"""Central configuration and shared constants.

Anything that more than one module needs (column names, allowed values, default
paths) lives here so training and serving can never drift apart.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("BANKLENS_DATA_DIR", PROJECT_ROOT / "data"))
DEFAULT_MODEL_PATH = Path(
    os.getenv("BANKLENS_MODEL_PATH", PROJECT_ROOT / "models_store" / "fraud_model.joblib")
)

# Transaction schema (matches the public PaySim dataset on Kaggle).
TRANSACTION_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
NUMERIC_TRANSACTION_COLUMNS = (
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)
LABEL_COLUMN = "isFraud"

# Complaint triage.
COMPLAINT_CATEGORIES = ("fraud", "billing", "account_access", "service", "other")
COMPLAINT_PRIORITIES = ("low", "medium", "high")
MIN_COMPLAINT_CHARS = 10
MAX_COMPLAINT_CHARS = 2000
