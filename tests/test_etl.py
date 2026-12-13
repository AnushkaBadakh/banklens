import numpy as np
import pandas as pd
import pytest

from banklens.config import TRANSACTION_TYPES
from banklens.etl.features import FEATURE_NAMES, FeatureBuilder, clean_complaint_text
from banklens.etl.loader import DataLoader
from banklens.etl.synthetic import generate_complaints, generate_transactions
from banklens.etl.validator import (
    ComplaintValidator,
    DataValidationError,
    TransactionValidator,
)


def make_row(**overrides) -> pd.DataFrame:
    row = {
        "step": 5,
        "type": "TRANSFER",
        "amount": 100.0,
        "oldbalanceOrg": 500.0,
        "newbalanceOrig": 400.0,
        "oldbalanceDest": 50.0,
        "newbalanceDest": 150.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


# Synthetic data ---------------------------------------------------------------


def test_generate_transactions_shape_and_fraud_rate():
    df = generate_transactions(n=5_000, fraud_rate=0.04, seed=3)
    assert len(df) == 5_000
    assert df["isFraud"].sum() == 200
    assert set(df["type"]) <= set(TRANSACTION_TYPES)


def test_generate_transactions_is_reproducible():
    a = generate_transactions(n=500, seed=9)
    b = generate_transactions(n=500, seed=9)
    pd.testing.assert_frame_equal(a, b)


def test_fraud_only_happens_in_transfer_and_cash_out():
    df = generate_transactions(n=5_000, seed=4)
    assert set(df.loc[df["isFraud"] == 1, "type"]) <= {"TRANSFER", "CASH_OUT"}


def test_generated_transactions_pass_validation():
    TransactionValidator().validate(generate_transactions(n=1_000), require_label=True)


@pytest.mark.parametrize("kwargs", [{"n": 0}, {"fraud_rate": 0.0}, {"fraud_rate": 0.9}])
def test_generate_transactions_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        generate_transactions(**kwargs)


def test_generate_complaints_has_all_categories():
    df = generate_complaints(n=400, seed=2)
    assert set(df["category"]) == {"fraud", "billing", "account_access", "service", "other"}
    assert df["narrative"].str.len().min() >= 10


# Loader -----------------------------------------------------------------------


def test_loader_reads_transactions(tmp_path):
    path = tmp_path / "tx.csv"
    generate_transactions(n=100).to_csv(path, index=False)
    assert len(DataLoader().load_transactions(path)) == 100
    assert len(DataLoader().load_transactions(path, nrows=10)) == 10


def test_loader_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DataLoader().load_transactions(tmp_path / "nope.csv")


def test_loader_maps_cfpb_columns_and_drops_empty_narratives(tmp_path):
    path = tmp_path / "cfpb.csv"
    pd.DataFrame(
        {
            "Complaint ID": [1, 2, 3],
            "Product": ["Credit card", "Mortgage", "Credit card"],
            "Consumer complaint narrative": [
                "I was charged twice for one order.",
                None,
                "Locked out.",
            ],
        }
    ).to_csv(path, index=False)
    df = DataLoader().load_complaints(path)
    assert list(df["complaint_id"]) == [1, 3]
    assert {"narrative", "product"} <= set(df.columns)


def test_loader_complaints_requires_narrative_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="narrative"):
        DataLoader().load_complaints(path)


# Validator --------------------------------------------------------------------


def test_validator_accepts_good_data():
    assert len(TransactionValidator().validate(make_row())) == 1


def test_validator_reports_missing_columns():
    with pytest.raises(DataValidationError, match="missing columns"):
        TransactionValidator().validate(make_row().drop(columns=["amount"]))


def test_validator_rejects_empty_frame():
    with pytest.raises(DataValidationError, match="no rows"):
        TransactionValidator().validate(make_row().iloc[0:0])


def test_validator_reports_all_problems_at_once():
    df = make_row(amount=-5.0, type="BARTER")
    df.loc[0, "oldbalanceOrg"] = np.nan
    with pytest.raises(DataValidationError) as exc_info:
        TransactionValidator().validate(df)
    issues = " ".join(exc_info.value.issues)
    assert "amount: 1 negative" in issues
    assert "oldbalanceOrg: 1 null" in issues
    assert "BARTER" in issues


def test_validator_rejects_non_numeric_amount():
    with pytest.raises(DataValidationError, match="must be numeric"):
        TransactionValidator().validate(make_row(amount="lots"))


def test_validator_checks_label_values_when_required():
    df = make_row(isFraud=2)
    TransactionValidator().validate(df)  # label not required
    with pytest.raises(DataValidationError, match="isFraud"):
        TransactionValidator().validate(df, require_label=True)


def test_validator_type_check_is_case_insensitive():
    TransactionValidator().validate(make_row(type=" transfer "))


def test_complaint_validator():
    ok = pd.DataFrame({"narrative": ["I was charged twice for one order."]})
    assert len(ComplaintValidator().validate(ok)) == 1
    with pytest.raises(DataValidationError, match="shorter than"):
        ComplaintValidator().validate(pd.DataFrame({"narrative": ["hi"]}))
    with pytest.raises(DataValidationError, match="missing"):
        ComplaintValidator().validate(pd.DataFrame({"text": ["x" * 20]}))


# Feature builder --------------------------------------------------------------


def test_features_have_fixed_columns_and_order():
    out = FeatureBuilder().fit_transform(make_row())
    assert list(out.columns) == FEATURE_NAMES
    assert out.dtypes.map(lambda d: np.issubdtype(d, np.number)).all()


def test_features_compute_balance_errors_and_flags():
    # A drained account whose destination balance never changed.
    out = (
        FeatureBuilder()
        .transform(
            make_row(
                type="CASH_OUT",
                amount=1000.0,
                oldbalanceOrg=1000.0,
                newbalanceOrig=0.0,
                oldbalanceDest=0.0,
                newbalanceDest=0.0,
            )
        )
        .iloc[0]
    )
    assert out["error_balance_orig"] == 0.0
    assert out["error_balance_dest"] == 1000.0
    assert out["orig_emptied"] == 1.0
    assert out["dest_was_empty"] == 1.0
    assert out["type_CASH_OUT"] == 1.0
    assert out["type_TRANSFER"] == 0.0


def test_clean_text_keeps_the_space_after_a_masked_card():
    assert (
        clean_complaint_text("My card 4111 1111 1111 1111 is locked") == "My card [CARD] is locked"
    )
    assert clean_complaint_text("card 4111-1111-1111-1111, locked") == "card [CARD], locked"


def test_features_step_hour_wraps_every_24():
    assert FeatureBuilder().transform(make_row(step=50)).iloc[0]["step_hour"] == 2.0


def test_features_unknown_type_gives_all_zero_one_hot():
    out = FeatureBuilder().transform(make_row(type="MYSTERY")).iloc[0]
    assert sum(out[f"type_{t}"] for t in TRANSACTION_TYPES) == 0.0


def test_features_do_not_mutate_input_and_keep_index():
    df = make_row()
    df.index = [42]
    before = df.copy()
    out = FeatureBuilder().transform(df)
    pd.testing.assert_frame_equal(df, before)
    assert list(out.index) == [42]


def test_features_missing_column_raises_key_error():
    with pytest.raises(KeyError, match="amount"):
        FeatureBuilder().transform(make_row().drop(columns=["amount"]))


# Text cleaning ----------------------------------------------------------------


def test_clean_text_masks_pii_and_collapses_whitespace():
    raw = "Call  me at   jane.doe@mail.com about card 4111 1111 1111 1111 and account 123456789012."
    cleaned = clean_complaint_text(raw)
    assert "jane.doe@mail.com" not in cleaned
    assert "4111" not in cleaned
    assert "123456789012" not in cleaned
    assert "[EMAIL]" in cleaned and "[CARD]" in cleaned and "[NUMBER]" in cleaned
    assert "  " not in cleaned


def test_clean_text_handles_redaction_marks_none_and_length():
    assert "[REDACTED]" in clean_complaint_text("My name is XXXX and I was charged.")
    assert clean_complaint_text(None) == ""
    assert len(clean_complaint_text("a" * 5000, max_chars=100)) == 100
