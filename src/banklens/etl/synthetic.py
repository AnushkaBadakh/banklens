"""Synthetic data generators.

The real datasets (PaySim on Kaggle, the CFPB complaint database) need a download,
so these generators let the whole project run, train and be tested offline. The
transaction schema matches PaySim, so you can swap in the real CSV unchanged.

Run `python -m banklens.etl.synthetic --out data` to write both CSVs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from banklens.config import TRANSACTION_TYPES


def generate_transactions(
    n: int = 20_000, fraud_rate: float = 0.02, seed: int = 42
) -> pd.DataFrame:
    """PaySim-style transactions with a small, learnable-but-not-trivial fraud pattern.

    Fraud only occurs in TRANSFER and CASH_OUT, usually drains the origin account and
    often leaves the destination balance untouched. A few legitimate transactions also
    empty accounts, so a single rule cannot separate the classes.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")

    rng = np.random.default_rng(seed)
    types = rng.choice(np.array(TRANSACTION_TYPES), size=n, p=[0.22, 0.35, 0.01, 0.34, 0.08])
    step = rng.integers(1, 744, size=n)

    old_org = np.round(rng.lognormal(9.0, 1.5, size=n), 2)
    amount = np.round(rng.lognormal(7.5, 1.4, size=n), 2)
    is_cash_in = types == "CASH_IN"
    amount = np.where(is_cash_in, amount, np.minimum(amount, old_org))

    risky_type = np.isin(types, ["CASH_OUT", "TRANSFER"])
    drain_legit = risky_type & (rng.random(n) < 0.03)
    amount = np.where(drain_legit, old_org, amount)

    old_dest = np.round(rng.lognormal(8.5, 1.8, size=n), 2)
    old_dest = np.where(rng.random(n) < 0.35, 0.0, old_dest)
    old_dest = np.where(np.isin(types, ["PAYMENT", "DEBIT"]), 0.0, old_dest)

    eligible = np.flatnonzero(risky_type)
    n_fraud = min(int(round(n * fraud_rate)), eligible.size)
    fraud_idx = rng.choice(eligible, size=n_fraud, replace=False)
    is_fraud = np.zeros(n, dtype=int)
    is_fraud[fraud_idx] = 1
    f = is_fraud == 1

    old_org = np.where(f, np.round(rng.lognormal(11.0, 1.0, size=n), 2), old_org)
    drain_all = rng.random(n) < 0.85
    fraction = rng.uniform(0.5, 0.95, size=n)
    fraud_amount = np.where(drain_all, old_org, np.round(old_org * fraction, 2))
    amount = np.where(f, fraud_amount, amount)
    old_dest = np.where(f & (rng.random(n) < 0.7), 0.0, old_dest)

    new_org = np.where(is_cash_in, old_org + amount, old_org - amount)
    new_org = np.round(np.maximum(new_org, 0.0), 2)

    credits_dest = np.isin(types, ["CASH_OUT", "TRANSFER"])
    dest_not_updated = f & (rng.random(n) < 0.6)
    new_dest = np.where(credits_dest & ~dest_not_updated, old_dest + amount, old_dest)
    new_dest = np.round(new_dest, 2)

    orig_ids = rng.integers(10**8, 10**9, size=n)
    dest_ids = rng.integers(10**8, 10**9, size=n)
    name_dest = [
        f"{'M' if t == 'PAYMENT' else 'C'}{d}" for t, d in zip(types, dest_ids, strict=True)
    ]

    return pd.DataFrame(
        {
            "step": step,
            "type": types,
            "amount": amount,
            "nameOrig": [f"C{v}" for v in orig_ids],
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": name_dest,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": is_fraud,
            "isFlaggedFraud": ((types == "TRANSFER") & (amount > 200_000)).astype(int),
        }
    )


_MERCHANTS = ["QuickMart", "Metro Electronics", "CityFuel", "Orbit Travel", "Green Grocers"]
_PRODUCTS = ["Credit card", "Checking account", "Personal loan", "Mortgage", "Savings account"]

_TEMPLATES: dict[str, list[str]] = {
    "fraud": [
        "I noticed an unauthorized transaction of ${amount} at {merchant}. I did not make this "
        "purchase and I think my account was compromised.",
        "Someone stole my identity and opened a credit card in my name. I am a victim of fraud "
        "and need this investigated immediately.",
        "I got a phishing text that looked like it came from the bank, and then ${amount} was "
        "sent out of my account without my permission.",
        "There is a fraudulent charge of ${amount} from {merchant} on my statement. I never "
        "authorized it and my card is still in my wallet.",
    ],
    "billing": [
        "I was charged twice for the same purchase of ${amount} at {merchant}. The bank has not "
        "refunded the duplicate charge.",
        "My statement shows a late fee of ${amount} even though I paid on time. Please correct "
        "the incorrect amount.",
        "The interest on my loan was calculated wrongly and I was overcharged ${amount} this "
        "month. I want a refund.",
        "The billing amount on my latest statement is higher than what was agreed. I was "
        "overcharged ${amount}.",
    ],
    "account_access": [
        "I am locked out of my online banking after entering the wrong password and the reset "
        "link never arrives.",
        "I cannot log in to the mobile app since the last update and I cannot access my account "
        "to pay my bills.",
        "My account was frozen without any notice and I am not able to withdraw my salary.",
        "I forgot my password and the verification code is never delivered, so I am locked out.",
    ],
    "service": [
        "The customer service representative was rude and I was kept on hold for over two hours "
        "without a resolution.",
        "I have been waiting three weeks for a response to my request and nobody from support "
        "has called me back.",
        "The staff ignored my concern and gave me no clear answer. The service was very poor.",
        "Every time I call I wait on hold and the representative cannot help. I want proper "
        "support.",
    ],
    "other": [
        "I would like to know the process for adding a nominee to my savings plan.",
        "Please send me a copy of my annual tax certificate for last year.",
        "I am writing to ask what documents are needed to update my registered address.",
        "Could you tell me when the new product brochure will be available?",
    ],
}


def generate_complaints(n: int = 500, seed: int = 7) -> pd.DataFrame:
    """Template-based complaints with a ground-truth `category` column."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    categories = list(_TEMPLATES)
    chosen = rng.choice(categories, size=n, p=[0.25, 0.25, 0.2, 0.2, 0.1])
    rows = []
    for i, cat in enumerate(chosen, start=1):
        template = _TEMPLATES[str(cat)][int(rng.integers(0, len(_TEMPLATES[str(cat)])))]
        narrative = template.format(
            amount=int(rng.integers(50, 5000)),
            merchant=_MERCHANTS[int(rng.integers(0, len(_MERCHANTS)))],
        )
        rows.append(
            {
                "complaint_id": i,
                "product": _PRODUCTS[int(rng.integers(0, len(_PRODUCTS)))],
                "narrative": narrative,
                "category": str(cat),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic BankLens datasets")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--n-transactions", type=int, default=50_000)
    parser.add_argument("--n-complaints", type=int, default=500)
    parser.add_argument("--fraud-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    tx_path = args.out / "transactions.csv"
    cp_path = args.out / "complaints.csv"
    generate_transactions(args.n_transactions, args.fraud_rate, args.seed).to_csv(
        tx_path, index=False
    )
    generate_complaints(args.n_complaints, args.seed).to_csv(cp_path, index=False)
    print(f"Wrote {tx_path} and {cp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
