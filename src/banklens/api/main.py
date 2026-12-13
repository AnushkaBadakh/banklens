"""FastAPI application.

    uvicorn banklens.api.main:app --reload

Interactive docs are served at /docs.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from banklens import __version__
from banklens.api.schemas import ComplaintIn, HealthOut, ScoreOut, TransactionIn
from banklens.config import DEFAULT_MODEL_PATH
from banklens.etl.validator import DataValidationError
from banklens.genai.backends import get_backend
from banklens.genai.complaint_analyser import AnalysisResult, ComplaintAnalyser
from banklens.models.fraud_model import FraudModel

logger = logging.getLogger("banklens.api")


def _load_model(path: Path) -> FraudModel | None:
    if not path.is_file():
        logger.warning("No model at %s. Run `python -m banklens.models.train` first.", path)
        return None
    try:
        return FraudModel.load(path)
    except Exception:
        logger.exception("Could not load model from %s", path)
        return None


def create_app(
    model: FraudModel | None = None,
    analyser: ComplaintAnalyser | None = None,
    model_path: str | Path | None = None,
    load_default_model: bool = True,
) -> FastAPI:
    """Build the app. Dependencies can be injected, which keeps tests fast and offline."""
    app = FastAPI(
        title="BankLens",
        version=__version__,
        description="Fraud scoring for transactions and LLM triage for customer complaints.",
    )

    if model is None and load_default_model:
        model = _load_model(Path(model_path) if model_path else DEFAULT_MODEL_PATH)
    app.state.model = model
    app.state.analyser = analyser or ComplaintAnalyser(get_backend())

    @app.get("/health", response_model=HealthOut, tags=["meta"])
    def health() -> HealthOut:
        return HealthOut(
            status="ok",
            model_loaded=app.state.model is not None,
            llm_backend=app.state.analyser.backend.name,
        )

    @app.post("/score-transaction", response_model=ScoreOut, tags=["fraud"])
    def score_transaction(payload: TransactionIn) -> ScoreOut:
        fraud_model: FraudModel | None = app.state.model
        if fraud_model is None:
            raise HTTPException(status_code=503, detail="Fraud model is not loaded")
        frame = pd.DataFrame([payload.model_dump()])
        try:
            result = fraud_model.predict(frame).iloc[0]
        except DataValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return ScoreOut(
            fraud_probability=round(float(result["fraud_probability"]), 4),
            is_fraud=bool(result["is_fraud"]),
            risk_level=str(result["risk_level"]),
            threshold=round(float(fraud_model.threshold), 4),
        )

    @app.post("/summarize-complaint", response_model=AnalysisResult, tags=["complaints"])
    def summarize_complaint(payload: ComplaintIn) -> AnalysisResult:
        try:
            return app.state.analyser.analyze(payload.text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()
