
"""Compare the Random Forest against a plain Logistic Regression baseline."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from banklens.config import LABEL_COLUMN
from banklens.etl.features import FeatureBuilder


df = pd.read_csv("data/transactions.csv")

X = df.drop(columns=[LABEL_COLUMN])
y = df[LABEL_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42,
)

baseline = make_pipeline(
    FeatureBuilder(),
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000),
)

baseline.fit(X_train, y_train)

proba = baseline.predict_proba(X_test)[:, 1]
predicted = proba >= 0.5

print(f"precision               {precision_score(y_test, predicted, zero_division=0):.4f}")
print(f"recall                  {recall_score(y_test, predicted):.4f}")
print(f"average_precision       {average_precision_score(y_test, proba):.4f}")
