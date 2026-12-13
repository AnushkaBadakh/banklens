"""Training entry point.

python -m banklens.models.train --generate-rows 50000
python -m banklens.models.train --data path/to/PS_20174392719_1491204439457_log.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from banklens.config import DATA_DIR, DEFAULT_MODEL_PATH
from banklens.etl.loader import DataLoader
from banklens.etl.synthetic import generate_transactions
from banklens.models.fraud_model import FraudModel


def train(
    data_path: str | Path,
    out_path: str | Path,
    generate_rows: int = 0,
    seed: int = 42,
    test_size: float = 0.2,
) -> dict:
    data_path = Path(data_path)
    out_path = Path(out_path)

    if not data_path.exists():
        if generate_rows <= 0:
            raise FileNotFoundError(
                f"{data_path} not found. Provide a PaySim CSV with --data, "
                "or pass --generate-rows N to create synthetic data."
            )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        generate_transactions(generate_rows, seed=seed).to_csv(data_path, index=False)

    df = DataLoader().load_transactions(data_path)
    model = FraudModel(random_state=seed)
    metrics = model.fit(df, test_size=test_size)
    model.save(out_path)
    out_path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the BankLens fraud model")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "transactions.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--generate-rows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args(argv)

    metrics = train(args.data, args.out, args.generate_rows, args.seed, args.test_size)
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
