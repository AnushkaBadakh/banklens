import pytest
from fastapi.testclient import TestClient

from banklens.api.main import create_app
from banklens.genai.complaint_analyser import ComplaintAnalyser


def test_health_reports_model_and_backend(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "llm_backend": "rules"}


def test_health_when_model_missing(client_without_model):
    assert client_without_model.get("/health").json()["model_loaded"] is False


def test_score_flags_drained_account(client, fraud_payload):
    response = client.post("/score-transaction", json=fraud_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["is_fraud"] is True
    assert body["risk_level"] == "HIGH"
    assert 0.7 < body["fraud_probability"] <= 1.0


def test_score_passes_normal_payment(client, normal_payload):
    body = client.post("/score-transaction", json=normal_payload).json()
    assert body["is_fraud"] is False
    assert body["risk_level"] == "LOW"
    assert set(body) == {"fraud_probability", "is_fraud", "risk_level", "threshold"}


def test_score_accepts_lowercase_type_and_default_step(client, normal_payload):
    payload = {**normal_payload, "type": "payment"}
    del payload["step"]
    assert client.post("/score-transaction", json=payload).status_code == 200


@pytest.mark.parametrize(
    "change",
    [
        {"amount": -10},
        {"type": "BARTER"},
        {"oldbalanceOrg": "lots"},
        {"newbalanceDest": None},
    ],
)
def test_score_rejects_invalid_payloads(client, normal_payload, change):
    assert client.post("/score-transaction", json={**normal_payload, **change}).status_code == 422


def test_score_rejects_missing_field(client, normal_payload):
    del normal_payload["amount"]
    assert client.post("/score-transaction", json=normal_payload).status_code == 422


def test_score_returns_503_without_model(client_without_model, normal_payload):
    response = client_without_model.post("/score-transaction", json=normal_payload)
    assert response.status_code == 503
    assert "not loaded" in response.json()["detail"]


def test_summarize_complaint_fraud(client):
    response = client.post(
        "/summarize-complaint",
        json={"text": "There is an unauthorized charge on my card and I did not make it."},
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["category"], body["priority"]) == ("fraud", "high")
    assert body["backend"] == "rules" and body["fallback_used"] is False
    assert body["summary"]


def test_summarize_complaint_rejects_short_text(client):
    assert client.post("/summarize-complaint", json={"text": "help"}).status_code == 422


def test_summarize_complaint_rejects_missing_text(client):
    assert client.post("/summarize-complaint", json={}).status_code == 422


def test_summarize_complaint_text_that_is_only_masked_data_returns_422(client):
    response = client.post("/summarize-complaint", json={"text": "123456789012 1234567890123"})
    assert response.status_code == 422


def test_summarize_survives_a_broken_llm(trained_model):
    class Exploding:
        name = "exploding"

        def complete(self, prompt):
            raise RuntimeError("never reaches the caller as an unhandled crash?")

    # A non-LLMBackendError crash is a programming error, not an LLM failure, so it must
    # not be silently swallowed.
    app = create_app(
        model=trained_model, analyser=ComplaintAnalyser(Exploding()), load_default_model=False
    )
    with pytest.raises(RuntimeError):
        TestClient(app).post(
            "/summarize-complaint", json={"text": "I was charged twice for one purchase."}
        )


def test_openapi_docs_expose_both_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/score-transaction" in paths and "/summarize-complaint" in paths


def test_default_app_loads_model_from_path(trained_model, tmp_path, normal_payload):
    path = trained_model.save(tmp_path / "m.joblib")
    app = create_app(model_path=path)
    assert TestClient(app).post("/score-transaction", json=normal_payload).status_code == 200


def test_default_app_survives_missing_or_corrupt_model(tmp_path, normal_payload):
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not a model")
    for path in (tmp_path / "missing.joblib", corrupt):
        client = TestClient(create_app(model_path=path))
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/score-transaction", json=normal_payload).status_code == 503
