"""Data quality checks. Fail loudly, with every problem listed at once."""

from __future__ import annotations

import pandas as pd
from pandas.api.types import is_numeric_dtype

from banklens.config import (
    LABEL_COLUMN,
    MIN_COMPLAINT_CHARS,
    NUMERIC_TRANSACTION_COLUMNS,
    TRANSACTION_TYPES,
)


class DataValidationError(ValueError):
    """Raised when a DataFrame does not meet the expected schema or quality bar."""

    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("; ".join(issues))


class TransactionValidator:
    """Checks a transactions DataFrame before it reaches feature building."""

    def validate(self, df: pd.DataFrame, require_label: bool = False) -> pd.DataFrame:
        required = [*NUMERIC_TRANSACTION_COLUMNS, "type"]
        if require_label:
            required.append(LABEL_COLUMN)

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise DataValidationError([f"missing columns: {missing}"])
        if df.empty:
            raise DataValidationError(["no rows to validate"])

        issues: list[str] = []

        for col in required:
            n_null = int(df[col].isna().sum())
            if n_null:
                issues.append(f"{col}: {n_null} null values")

        for col in NUMERIC_TRANSACTION_COLUMNS:
            if not is_numeric_dtype(df[col]):
                issues.append(f"{col}: must be numeric")
                continue
            n_negative = int((df[col] < 0).sum())
            if n_negative:
                issues.append(f"{col}: {n_negative} negative values")

        types = df["type"].dropna().astype(str).str.strip().str.upper()
        unknown = sorted(set(types[~types.isin(TRANSACTION_TYPES)]))
        if unknown:
            issues.append(f"type: unknown values {unknown}")

        if require_label:
            labels = df[LABEL_COLUMN].dropna()
            n_bad = int((~labels.isin([0, 1])).sum())
            if n_bad:
                issues.append(f"{LABEL_COLUMN}: {n_bad} values outside {{0, 1}}")

        if issues:
            raise DataValidationError(issues)
        return df


class ComplaintValidator:
    """Checks a complaints DataFrame."""

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        if "narrative" not in df.columns:
            raise DataValidationError(["missing columns: ['narrative']"])
        if df.empty:
            raise DataValidationError(["no rows to validate"])

        text = df["narrative"].fillna("").astype(str).str.strip()
        n_short = int((text.str.len() < MIN_COMPLAINT_CHARS).sum())
        if n_short:
            raise DataValidationError(
                [f"narrative: {n_short} rows shorter than {MIN_COMPLAINT_CHARS} characters"]
            )
        return df
