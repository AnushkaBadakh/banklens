"""Compare fraud model performance across feature sets."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from banklens.config import LABEL_COLUMN
from banklens.etl.features import FeatureBuilder
from banklens.models.fraud_model import FraudModel

SEED = 42

df = pd.read_csv("data/transactions.csv")
X = df.drop(columns=[LABEL_COLUMN])
y = df[LABEL_COLUMN].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=SEED,
)

builder = FeatureBuilder()
train_features = builder.fit_transform(X_train)
test_features = builder.transform(X_test)

# Full-feature model
full_model = FraudModel(random_state=SEED)
full_model.pipeline.fit(X_train, y_train)

full_oob = np.nan_to_num(full_model.pipeline.named_steps["clf"].oob_decision_function_[:, 1])
full_threshold = full_model._tune_threshold(y_train.to_numpy(), full_oob)
full_probabilities = full_model.predict_proba(X_test)

# Reduced model without balance-related features
balance_features = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "error_balance_orig",
    "error_balance_dest",
    "orig_emptied",
    "dest_was_empty",
    "amount_to_balance_ratio",
]

reduced_train = train_features.drop(columns=balance_features)
reduced_test = test_features.drop(columns=balance_features)

reduced_clf = RandomForestClassifier(
    n_estimators=200,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    oob_score=True,
    n_jobs=-1,
    random_state=SEED,
)
reduced_clf.fit(reduced_train, y_train)

reduced_oob = np.nan_to_num(reduced_clf.oob_decision_function_[:, 1])
reduced_threshold = full_model._tune_threshold(y_train.to_numpy(), reduced_oob)
reduced_probabilities = reduced_clf.predict_proba(reduced_test)[:, 1]

# Type-only model
type_columns = [c for c in train_features.columns if c.startswith("type_")]

type_clf = RandomForestClassifier(
    n_estimators=200,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=SEED,
)
type_clf.fit(train_features[type_columns], y_train)
type_probabilities = type_clf.predict_proba(test_features[type_columns])[:, 1]

# Print evaluation
print(f"Dataset rows: {len(df):,}")
print(f"Training rows: {len(X_train):,}")
print(f"Test rows: {len(X_test):,}")
print(f"Fraud cases in test: {int(y_test.sum())}")

results = [
    ("Full features", full_probabilities, full_threshold),
    ("Reduced features", reduced_probabilities, reduced_threshold),
]

for name, probabilities, threshold in results:
    predictions = (probabilities >= threshold).astype(int)

    print(f"\n{name}")
    print(f"Threshold:         {threshold:.4f}")
    print(f"Average precision: {average_precision_score(y_test, probabilities):.4f}")
    print(f"Precision:         {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall:            {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1:                {f1_score(y_test, predictions, zero_division=0):.4f}")

print("\nType-only experiment")
print(f"Average precision: {average_precision_score(y_test, type_probabilities):.4f}")

# Feature importance
feature_importance = pd.Series(
    full_model.pipeline.named_steps["clf"].feature_importances_,
    index=train_features.columns,
).sort_values(ascending=False)

print("\nTop 15 feature importances:")
print(feature_importance.head(15).round(4).to_string())

# How often does the origin balance fail to add up?
mismatch = train_features["error_balance_orig"].abs() > 0.01
print("\nOrigin mismatch, fraud:", f"{mismatch[y_train == 1].mean():.2%}")
print("Origin mismatch, legitimate:", f"{mismatch[y_train == 0].mean():.2%}")

# Only values known before the transaction is processed
pre = [
    "step_hour",
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "dest_was_empty",
    "amount_to_balance_ratio",
]
pre += [c for c in train_features.columns if c.startswith("type_")]

pre_clf = RandomForestClassifier(
    n_estimators=200,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=SEED,
)
pre_clf.fit(train_features[pre], y_train)
ap = average_precision_score(y_test, pre_clf.predict_proba(test_features[pre])[:, 1])
print("Pre-transaction average precision:", f"{ap:.4f}")

takes_all = (train_features["amount"] - train_features["oldbalanceOrg"]).abs() < 0.01
print("Takes entire balance, fraud:", f"{takes_all[y_train == 1].mean():.2%}")
print("Takes entire balance, legitimate:", f"{takes_all[y_train == 0].mean():.2%}")
