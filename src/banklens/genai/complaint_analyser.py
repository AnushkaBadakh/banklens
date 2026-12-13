"""Complaint triage: prompt an LLM, parse its JSON, validate it, fall back if needed."""

from __future__ import annotations

import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from banklens.config import MIN_COMPLAINT_CHARS
from banklens.etl.features import clean_complaint_text
from banklens.genai.backends import LLMBackend, LLMBackendError, RuleBasedBackend
from banklens.genai.prompts import build_prompt

logger = logging.getLogger(__name__)


class ComplaintAnalysis(BaseModel):
    """The structure the LLM is asked to return. Anything else is rejected."""

    category: Literal["fraud", "billing", "account_access", "service", "other"]
    priority: Literal["low", "medium", "high"]
    summary: str = Field(min_length=1, max_length=300)

    @field_validator("category", "priority", mode="before")
    @classmethod
    def _normalise_label(cls, value):
        return value.strip().lower().replace(" ", "_") if isinstance(value, str) else value

    @field_validator("summary", mode="before")
    @classmethod
    def _trim_summary(cls, value):
        return value.strip()[:300] if isinstance(value, str) else value


class AnalysisResult(ComplaintAnalysis):
    """What the API returns: the validated analysis plus how it was produced."""

    backend: str
    fallback_used: bool = False


_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\[(?:EMAIL|CARD|NUMBER|REDACTED)\]")


def extract_json(raw: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates fences and chatter)."""
    text = _FENCE_RE.sub("", raw or "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in model output")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON is not an object")
    return parsed


class ComplaintAnalyser:
    """Wraps any backend with cleaning, strict validation and a safe fallback.

    LLMs sometimes time out, add prose around the JSON, or invent categories. None of
    that should become a 500 error, so any failure falls back to the rule-based backend
    and the result says so via `fallback_used`.
    """

    def __init__(self, backend: LLMBackend | None = None):
        self.backend: LLMBackend = backend or RuleBasedBackend()
        self._fallback = RuleBasedBackend()

    def analyze(self, text: str) -> AnalysisResult:
        cleaned = clean_complaint_text(text)
        # Judge length on real words: masked placeholders like [NUMBER] carry no content.
        meaningful = _PLACEHOLDER_RE.sub("", cleaned).strip()
        if len(meaningful) < MIN_COMPLAINT_CHARS:
            raise ValueError(
                f"Complaint must have at least {MIN_COMPLAINT_CHARS} characters of text"
            )

        prompt = build_prompt(cleaned)
        try:
            analysis = self._parse(self.backend.complete(prompt))
            return AnalysisResult(**analysis.model_dump(), backend=self.backend.name)
        except (LLMBackendError, ValueError) as exc:
            if self.backend.name == self._fallback.name:
                raise
            logger.warning(
                "%s backend failed (%s); using rule-based fallback", self.backend.name, exc
            )
            analysis = self._parse(self._fallback.complete(prompt))
            return AnalysisResult(
                **analysis.model_dump(), backend=self._fallback.name, fallback_used=True
            )

    @staticmethod
    def _parse(raw: str) -> ComplaintAnalysis:
        # pydantic.ValidationError and json.JSONDecodeError are both ValueError subclasses.
        return ComplaintAnalysis(**extract_json(raw))
