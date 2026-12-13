import pandas as pd
import pytest

from banklens.etl.synthetic import generate_complaints, main


def test_synthetic_cli_writes_both_csvs(tmp_path, capsys):
    code = main(
        ["--out", str(tmp_path), "--n-transactions", "500", "--n-complaints", "40", "--seed", "3"]
    )
    assert code == 0
    assert len(pd.read_csv(tmp_path / "transactions.csv")) == 500
    assert len(pd.read_csv(tmp_path / "complaints.csv")) == 40
    assert "Wrote" in capsys.readouterr().out


def test_generate_complaints_rejects_non_positive_n():
    with pytest.raises(ValueError):
        generate_complaints(n=0)
