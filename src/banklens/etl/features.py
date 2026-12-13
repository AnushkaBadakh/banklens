"""Feature engineering shared by training and serving.

`FeatureBuilder` is a scikit-learn transformer that is the first step of the model
pipeline, so the exact same code runs at training time and inside the API. That
rules out the classic train/serve skew bug.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from banklens.config import MAX_COMPLAINT_CHARS, NUMERIC_TRANSACTION_COLUMNS, TRANSACTION_TYPES

FEATURE_NAMES: list[str] = [
    "step_hour",
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "error_balance_orig",
    "error_balance_dest",
    "orig_emptied",
    "dest_was_empty",
    "amount_to_balance_ratio",
    *[f"type_{t}" for t in TRANSACTION_TYPES],
]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Turns raw transaction columns into the numeric features the model uses.

    The one-hot columns come from the fixed `TRANSACTION_TYPES` list, not from the
    training data, so an unseen type produces all zeros instead of a shape mismatch.
    """

    def fit(self, X: pd.DataFrame, y=None) -> FeatureBuilder:
        self._check_columns(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_columns(X)
        amount = X["amount"].astype(float)
        old_org = X["oldbalanceOrg"].astype(float)
        new_org = X["newbalanceOrig"].astype(float)
        old_dest = X["oldbalanceDest"].astype(float)
        new_dest = X["newbalanceDest"].astype(float)
        tx_type = X["type"].astype(str).str.strip().str.upper()

        out = pd.DataFrame(index=X.index)
        out["step_hour"] = (X["step"].astype(float) % 24).astype(float)
        out["amount"] = amount
        out["log_amount"] = np.log1p(amount)
        out["oldbalanceOrg"] = old_org
        out["newbalanceOrig"] = new_org
        out["oldbalanceDest"] = old_dest
        out["newbalanceDest"] = new_dest
        # Balances that do not add up are one of the strongest fraud signals.
        out["error_balance_orig"] = new_org + amount - old_org
        out["error_balance_dest"] = old_dest + amount - new_dest
        out["orig_emptied"] = ((new_org == 0) & (old_org > 0)).astype(float)
        out["dest_was_empty"] = (old_dest == 0).astype(float)
        out["amount_to_balance_ratio"] = amount / (old_org + 1.0)
        for t in TRANSACTION_TYPES:
            out[f"type_{t}"] = (tx_type == t).astype(float)
        return out[FEATURE_NAMES]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(FEATURE_NAMES)

    @staticmethod
    def _check_columns(X: pd.DataFrame) -> None:
        missing = [c for c in (*NUMERIC_TRANSACTION_COLUMNS, "type") if c not in X.columns]
        if missing:
            raise KeyError(f"Missing required columns: {missing}")


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_CARD_RE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_LONG_NUMBER_RE = re.compile(r"\b\d{9,}\b")
_REDACTED_RE = re.compile(r"X{2,}")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_complaint_text(text: str, max_chars: int = MAX_COMPLAINT_CHARS) -> str:
    """Normalise complaint text and mask obvious personal identifiers.

    Runs before any text is sent to an LLM: emails, card-like numbers and long digit
    runs (account numbers) are replaced with placeholders.
    """
    if text is None:
        return ""
    cleaned = str(text)
    cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = _CARD_RE.sub("[CARD]", cleaned)
    cleaned = _LONG_NUMBER_RE.sub("[NUMBER]", cleaned)
    cleaned = _REDACTED_RE.sub("[REDACTED]", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned[:max_chars]
