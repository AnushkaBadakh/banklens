import pandas as pd
import pytest
from fastapi.testclient import TestClient

from banklens.api.main import create_app
from banklens.etl.synthetic import generate_transactions
from banklens.genai.complaint_analyser import ComplaintAnalyser
from banklens.models.fraud_model import FraudModel


@pytest.fixture(scope="session")
def transactions() -> pd.DataFrame:
    return generate_transactions(n=8_000, fraud_rate=0.03, seed=1)


@pytest.fixture(scope="session")
def trained_model(transactions) -> FraudModel:
    model = FraudModel(n_estimators=100, random_state=1)
    model.fit(transactions)
    return model


@pytest.fixture()
def client(trained_model) -> TestClient:
    app = create_app(model=trained_model, analyser=ComplaintAnalyser(), load_default_model=False)
    return TestClient(app)


@pytest.fixture()
def client_without_model() -> TestClient:
    app = create_app(model=None, analyser=ComplaintAnalyser(), load_default_model=False)
    return TestClient(app)


@pytest.fixture()
def fraud_payload() -> dict:
    return {
        "step": 12,
        "type": "TRANSFER",
        "amount": 181000.0,
        "oldbalanceOrg": 181000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    }


@pytest.fixture()
def normal_payload() -> dict:
    return {
        "step": 40,
        "type": "PAYMENT",
        "amount": 250.0,
        "oldbalanceOrg": 12000.0,
        "newbalanceOrig": 11750.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    }
