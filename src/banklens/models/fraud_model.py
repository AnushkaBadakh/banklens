"""Fraud classifier: feature building + Random Forest in one scikit-learn pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from banklens.config import LABEL_COLUMN
from banklens.etl.features import FeatureBuilder
from banklens.etl.validator import TransactionValidator

MODEL_FORMAT_VERSION = 1


class FraudModel:
    """Trains, evaluates, saves and serves the fraud classifier.

    Fraud is rare, so two things matter beyond plain accuracy:
    * `class_weight="balanced_subsample"` stops the forest ignoring the minority class.
    * The decision threshold is tuned on out-of-bag predictions (training data only),
      then metrics are reported on a held-out test split the tuning never saw.
    """

    def __init__(self, threshold: float = 0.5, n_estimators: int = 200, random_state: int = 42):
        self.threshold = threshold
        self.random_state = random_state
        self.metrics: dict = {}
        self.trained_at: str | None = None
        self.pipeline = Pipeline(
            [
                ("features", FeatureBuilder()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        oob_score=True,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    # Training ---------------------------------------------------------------

    def fit(self, df: pd.DataFrame, test_size: float = 0.2) -> dict:
        TransactionValidator().validate(df, require_label=True)
        y = df[LABEL_COLUMN].astype(int)
        if y.nunique() < 2:
            raise ValueError("Training data needs both fraud and non-fraud examples")
        X = df.drop(columns=[LABEL_COLUMN])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=self.random_state
        )
        self.pipeline.fit(X_train, y_train)

        oob_proba = np.nan_to_num(self.pipeline.named_steps["clf"].oob_decision_function_[:, 1])
        self.threshold = self._tune_threshold(y_train.to_numpy(), oob_proba)

        test_proba = self.predict_proba(X_test)
        self.metrics = self._evaluate(y_test.to_numpy(), test_proba)
        self.metrics.update(
            n_train=int(len(X_train)),
            n_test=int(len(X_test)),
            fraud_rate=round(float(y.mean()), 6),
        )
        self.trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return self.metrics

    @staticmethod
    def _tune_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
        precision, recall, thresholds = precision_recall_curve(y_true, proba)
        f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
        if len(thresholds) == 0:
            return 0.5
        best = float(thresholds[int(np.argmax(f1))])
        return float(np.clip(best, 0.05, 0.95))

    def _evaluate(self, y_true: np.ndarray, proba: np.ndarray) -> dict:
        y_pred = (proba >= self.threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return {
            "threshold": round(float(self.threshold), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
            "average_precision": round(float(average_precision_score(y_true, proba)), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

    # Inference --------------------------------------------------------------

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df)[:, 1]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        TransactionValidator().validate(df)
        proba = self.predict_proba(df)
        return pd.DataFrame(
            {
                "fraud_probability": proba,
                "is_fraud": proba >= self.threshold,
                "risk_level": [self.risk_level(p) for p in proba],
            },
            index=df.index,
        )

    @staticmethod
    def risk_level(probability: float) -> str:
        if probability >= 0.7:
            return "HIGH"
        if probability >= 0.3:
            return "MEDIUM"
        return "LOW"

    # Persistence ------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format_version": MODEL_FORMAT_VERSION,
                "pipeline": self.pipeline,
                "threshold": self.threshold,
                "metrics": self.metrics,
                "trained_at": self.trained_at,
                "random_state": self.random_state,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> FraudModel:
        """Load a model saved by `save`. Only load files you created yourself:
        joblib uses pickle, which can execute code from untrusted files."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        payload = joblib.load(path)
        if not isinstance(payload, dict) or payload.get("format_version") != MODEL_FORMAT_VERSION:
            raise ValueError(f"Unsupported model file: {path}")
        model = cls(threshold=payload["threshold"], random_state=payload.get("random_state", 42))
        model.pipeline = payload["pipeline"]
        model.metrics = payload.get("metrics", {})
        model.trained_at = payload.get("trained_at")
        return model
