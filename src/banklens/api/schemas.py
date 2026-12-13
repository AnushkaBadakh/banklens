"""Request and response models for the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from banklens.config import MAX_COMPLAINT_CHARS, MIN_COMPLAINT_CHARS

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class TransactionIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "step": 12,
                "type": "TRANSFER",
                "amount": 181000.0,
                "oldbalanceOrg": 181000.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            }
        }
    )

    step: int = Field(default=1, ge=0, description="Hour of the simulation, 0 to 743")
    type: TransactionType
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)

    @field_validator("type", mode="before")
    @classmethod
    def _normalise_type(cls, value):
        return value.strip().upper() if isinstance(value, str) else value


class ScoreOut(BaseModel):
    fraud_probability: float
    is_fraud: bool
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    threshold: float


class ComplaintIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "I was charged twice for the same purchase and nobody has refunded me."
            }
        }
    )

    text: str = Field(min_length=MIN_COMPLAINT_CHARS, max_length=MAX_COMPLAINT_CHARS * 5)


class HealthOut(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    llm_backend: str
