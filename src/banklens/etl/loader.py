"""Load raw CSV files into DataFrames."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class DataLoader:
    """Reads transaction and complaint CSVs.

    The complaint loader understands the column names used by the public CFPB
    Consumer Complaint Database and renames them to the short names used here.
    """

    COMPLAINT_RENAMES = {
        "Consumer complaint narrative": "narrative",
        "Product": "product",
        "Issue": "issue",
        "Complaint ID": "complaint_id",
    }

    def load_transactions(self, path: str | Path, nrows: int | None = None) -> pd.DataFrame:
        df = self._read_csv(path, nrows)
        df.columns = [str(c).strip() for c in df.columns]
        return df

    def load_complaints(self, path: str | Path, nrows: int | None = None) -> pd.DataFrame:
        df = self._read_csv(path, nrows)
        df.columns = [str(c).strip() for c in df.columns]
        df = df.rename(columns={k: v for k, v in self.COMPLAINT_RENAMES.items() if k in df.columns})
        if "narrative" not in df.columns:
            raise ValueError(
                "Complaint file needs a 'narrative' (or CFPB 'Consumer complaint narrative') column"
            )
        df = df.dropna(subset=["narrative"]).reset_index(drop=True)
        df["narrative"] = df["narrative"].astype(str)
        return df

    @staticmethod
    def _read_csv(path: str | Path, nrows: int | None) -> pd.DataFrame:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Data file not found: {path}")
        return pd.read_csv(path, nrows=nrows)
