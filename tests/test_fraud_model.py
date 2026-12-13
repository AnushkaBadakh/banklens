import numpy as np
import pandas as pd
import pytest

from banklens.etl.synthetic import generate_transactions
from banklens.etl.validator import DataValidationError
from banklens.models.fraud_model import FraudModel
from banklens.models.train import main as train_main
from banklens.models.train import train


def test_model_learns_the_fraud_pattern(trained_model):
    m = trained_model.metrics
    assert m["roc_auc"] > 0.95
    assert m["recall"] > 0.7
    assert m["precision"] > 0.6
    assert m["tp"] + m["fn"] > 0  # the test split really contains fraud


def test_metrics_are_internally_consistent(trained_model):
    m = trained_model.metrics
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == m["n_test"]
    assert m["n_train"] + m["n_test"] == 8_000
    assert 0.05 <= trained_model.threshold <= 0.95


def test_predict_returns_expected_columns(trained_model, transactions):
    out = trained_model.predict(transactions.head(20))
    assert list(out.columns) == ["fraud_probability", "is_fraud", "risk_level"]
    assert out["fraud_probability"].between(0, 1).all()
    assert set(out["risk_level"]) <= {"LOW", "MEDIUM", "HIGH"}
    assert out["is_fraud"].dtype == bool


def test_drained_account_scores_higher_than_normal_payment(trained_model):
    cases = pd.DataFrame(
        [
            dict(
                step=12,
                type="TRANSFER",
                amount=181000.0,
                oldbalanceOrg=181000.0,
                newbalanceOrig=0.0,
                oldbalanceDest=0.0,
                newbalanceDest=0.0,
            ),
            dict(
                step=40,
                type="PAYMENT",
                amount=250.0,
                oldbalanceOrg=12000.0,
                newbalanceOrig=11750.0,
                oldbalanceDest=0.0,
                newbalanceDest=0.0,
            ),
        ]
    )
    risky, safe = trained_model.predict(cases)["fraud_probability"]
    assert risky > 0.7
    assert safe < 0.1


def test_predict_ignores_extra_columns_and_label(trained_model, transactions):
    with_extras = transactions.head(5)  # still has nameOrig, isFraud, ...
    assert len(trained_model.predict(with_extras)) == 5


def test_predict_rejects_invalid_input(trained_model):
    bad = pd.DataFrame(
        [
            dict(
                step=1,
                type="TRANSFER",
                amount=-1.0,
                oldbalanceOrg=0.0,
                newbalanceOrig=0.0,
                oldbalanceDest=0.0,
                newbalanceDest=0.0,
            )
        ]
    )
    with pytest.raises(DataValidationError):
        trained_model.predict(bad)


@pytest.mark.parametrize(
    ("p", "level"),
    [(0.0, "LOW"), (0.29, "LOW"), (0.3, "MEDIUM"), (0.69, "MEDIUM"), (0.7, "HIGH"), (1.0, "HIGH")],
)
def test_risk_level_boundaries(p, level):
    assert FraudModel.risk_level(p) == level


def test_save_and_load_round_trip(trained_model, transactions, tmp_path):
    path = trained_model.save(tmp_path / "nested" / "model.joblib")
    loaded = FraudModel.load(path)
    sample = transactions.head(50)
    np.testing.assert_allclose(loaded.predict_proba(sample), trained_model.predict_proba(sample))
    assert loaded.threshold == trained_model.threshold
    assert loaded.metrics == trained_model.metrics


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FraudModel.load(tmp_path / "missing.joblib")


def test_load_rejects_wrong_format(tmp_path):
    import joblib

    path = tmp_path / "wrong.joblib"
    joblib.dump({"something": "else"}, path)
    with pytest.raises(ValueError, match="Unsupported"):
        FraudModel.load(path)


def test_fit_requires_both_classes():
    df = generate_transactions(n=500, seed=2)
    df["isFraud"] = 0
    with pytest.raises(ValueError, match="both fraud and non-fraud"):
        FraudModel(n_estimators=10).fit(df)


def test_fit_rejects_invalid_data():
    df = generate_transactions(n=500, seed=2)
    df.loc[0, "amount"] = -1
    with pytest.raises(DataValidationError):
        FraudModel(n_estimators=10).fit(df)


def test_training_is_deterministic(transactions):
    a = FraudModel(n_estimators=30, random_state=5)
    b = FraudModel(n_estimators=30, random_state=5)
    a.fit(transactions)
    b.fit(transactions)
    assert a.metrics == b.metrics


# Training CLI -----------------------------------------------------------------


def test_train_generates_data_when_missing(tmp_path):
    metrics = train(tmp_path / "tx.csv", tmp_path / "m.joblib", generate_rows=3_000, seed=3)
    assert (tmp_path / "tx.csv").exists()
    assert (tmp_path / "m.joblib").exists()
    assert (tmp_path / "m.metrics.json").exists()
    assert "roc_auc" in metrics


def test_train_without_data_or_generate_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate-rows"):
        train(tmp_path / "missing.csv", tmp_path / "m.joblib")


def test_train_cli_main(tmp_path, capsys):
    code = train_main(
        [
            "--data",
            str(tmp_path / "tx.csv"),
            "--out",
            str(tmp_path / "m.joblib"),
            "--generate-rows",
            "3000",
        ]
    )
    assert code == 0
    assert "Model saved" in capsys.readouterr().out
