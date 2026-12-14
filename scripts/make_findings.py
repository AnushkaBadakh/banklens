
"""Generate BankLens findings charts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split

from banklens.config import DEFAULT_MODEL_PATH, LABEL_COLUMN
from banklens.models.fraud_model import FraudModel


parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/transactions.csv")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--review-cost", type=float, default=5.0)
args = parser.parse_args()

OUT_DIR = Path("docs/images")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(args.data)
model = FraudModel.load(DEFAULT_MODEL_PATH)

X = df.drop(columns=[LABEL_COLUMN])
y = df[LABEL_COLUMN]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=args.seed
)

proba = model.predict_proba(X_test)
amount = X_test["amount"].to_numpy()
y_true = y_test.to_numpy()

# 1. Fraud rate by transaction type
by_type = df.groupby("type")[LABEL_COLUMN].agg(["sum", "mean"])

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(by_type.index, by_type["mean"] * 100)

for i, (cases, rate) in enumerate(
    zip(by_type["sum"], by_type["mean"], strict=True)
):
    ax.text(i, rate * 100, f"{int(cases)} cases",
            ha="center", va="bottom", fontsize=9)

ax.set_ylabel("Fraud rate (%)")
ax.set_title("Fraud rate by transaction type")
fig.tight_layout()
fig.savefig(OUT_DIR / "fraud-by-type.png", dpi=150)
plt.close(fig)

# 2. Transaction amount distribution
bins = np.logspace(0, np.log10(df["amount"].max() + 1), 50)

fig, ax = plt.subplots(figsize=(7, 4))

for label, flag in (("Normal", 0), ("Fraud", 1)):
    values = df.loc[df[LABEL_COLUMN] == flag, "amount"].clip(lower=1)
    ax.hist(
        values,
        bins=bins,
        weights=np.ones(len(values)) / len(values),
        alpha=0.65,
        label=label,
    )

ax.set_xscale("log")
ax.set_xlabel("Transaction amount (log scale)")
ax.set_ylabel("Share of group")
ax.set_title("Amounts: fraud vs normal")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "amount-distribution.png", dpi=150)
plt.close(fig)

# 3. Precision-recall curve
precision, recall, _ = precision_recall_curve(y_true, proba)

flagged = proba >= model.threshold
true_pos = int((flagged & (y_true == 1)).sum())

op_precision = true_pos / max(int(flagged.sum()), 1)
op_recall = true_pos / int(y_true.sum())

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(recall, precision)
ax.scatter(
    [op_recall],
    [op_precision],
    label=f"Threshold {model.threshold:.2f}",
    zorder=3,
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title(
    f"Precision vs recall (AP {average_precision_score(y_true, proba):.3f})"
)
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "precision-recall.png", dpi=150)
plt.close(fig)

# 4. Threshold cost analysis
thresholds = np.linspace(0.01, 0.99, 99)


def total_cost(threshold):
    flagged_at = proba >= threshold
    false_alarms = int((flagged_at & (y_true == 0)).sum())
    missed_fraud = float(
        amount[(~flagged_at) & (y_true == 1)].sum()
    )
    return false_alarms * args.review_cost + missed_fraud


costs = np.array([total_cost(t) for t in thresholds])
best_threshold = float(thresholds[costs.argmin()])

no_model_cost = float(amount[y_true == 1].sum())

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(thresholds, costs, label="Total cost")
ax.axhline(no_model_cost, linestyle="--", label="No model")
ax.axvline(model.threshold, linestyle=":", label="Chosen threshold")
ax.axvline(best_threshold, linestyle=":", label="Cheapest threshold")

ax.set_xlabel("Decision threshold")
ax.set_ylabel("Cost (missed fraud + review cost)")
ax.set_title(
    f"Threshold vs cost (assumed review cost: {args.review_cost:g})"
)
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "threshold-cost.png", dpi=150)
plt.close(fig)

chosen_cost = total_cost(model.threshold)

print(f"Test set: {len(y_true)} transactions, {int(y_true.sum())} fraud")
print(f"Fraud value in test set (no model): {no_model_cost:,.0f}")
print(f"Cost at chosen threshold: {chosen_cost:,.0f}")
print(f"Cheapest threshold: {best_threshold:.2f}")
print(f"Minimum cost: {costs.min():,.0f}")
print(f"Charts written to {OUT_DIR}")
