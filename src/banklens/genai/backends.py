"""Interchangeable LLM backends behind one tiny interface.

* `RuleBasedBackend`: offline keyword classifier. Needs no key or network, so tests,
  CI and demos always work. Also used as the fallback when a real LLM misbehaves.
* `AnthropicBackend`: Claude through the Messages API.
* `OllamaBackend`: a local model served by Ollama.

Each backend takes a prompt string and returns the model's raw text. Parsing and
validation happen in `ComplaintAnalyser`, so every backend gets the same safety net.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

import httpx

from banklens.genai.prompts import COMPLAINT_CLOSE, COMPLAINT_OPEN


class LLMBackendError(RuntimeError):
    """Raised when a backend cannot produce a response."""


class LLMBackend(Protocol):
    name: str

    def complete(self, prompt: str) -> str: ...


# Rule-based backend -----------------------------------------------------------

_KEYWORDS: dict[str, dict[str, int]] = {
    "fraud": {
        "unauthorized": 2,
        "unauthorised": 2,
        "fraud": 2,
        "scam": 2,
        "stolen": 2,
        "identity theft": 2,
        "stole my identity": 2,
        "did not make": 2,
        "didn't make": 2,
        "never authorized": 2,
        "without my permission": 2,
        "phishing": 2,
        "hacked": 2,
        "compromised": 2,
    },
    "billing": {
        "charged twice": 2,
        "double charge": 2,
        "duplicate charge": 2,
        "overcharged": 2,
        "late fee": 2,
        "refund": 1,
        "billing": 1,
        "statement": 1,
        "interest": 1,
        "incorrect amount": 2,
        "fee": 1,
    },
    "account_access": {
        "locked out": 2,
        "cannot log in": 2,
        "can't log in": 2,
        "password": 1,
        "login": 1,
        "access my account": 2,
        "frozen": 2,
        "reset": 1,
        "verification code": 1,
    },
    "service": {
        "rude": 2,
        "on hold": 2,
        "customer service": 1,
        "waiting": 1,
        "no response": 2,
        "nobody": 1,
        "ignored": 2,
        "poor": 1,
        "representative": 1,
        "support": 1,
    },
}
_URGENT_WORDS = ("immediately", "urgent", "lawyer", "attorney", "regulator", "lawsuit", "police")


def _extract_complaint(prompt: str) -> str:
    """Return the text between the LAST pair of complaint tags.

    The instructions at the top of the prompt mention the tags too, so the last pair is
    the one that wraps the real complaint.
    """
    start = prompt.rfind(COMPLAINT_OPEN)
    end = prompt.rfind(COMPLAINT_CLOSE)
    if start != -1 and end > start:
        return prompt[start + len(COMPLAINT_OPEN) : end].strip()
    return prompt


class RuleBasedBackend:
    """Keyword-scoring classifier that speaks the same JSON protocol as an LLM."""

    name = "rules"

    def complete(self, prompt: str) -> str:
        text = _extract_complaint(prompt)
        lowered = text.lower()

        scores = {
            category: sum(w for kw, w in words.items() if kw in lowered)
            for category, words in _KEYWORDS.items()
        }
        best = max(scores, key=lambda c: scores[c])
        category = best if scores[best] > 0 else "other"

        if category == "fraud" or any(w in lowered for w in _URGENT_WORDS):
            priority = "high"
        elif category in ("billing", "account_access"):
            priority = "medium"
        else:
            priority = "low"

        first_sentence = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
        summary = first_sentence[:160] or "No summary available."
        return json.dumps({"category": category, "priority": priority, "summary": summary})


# Hosted / local LLM backends ------------------------------------------------------


class AnthropicBackend:
    """Claude via the Anthropic Messages API (plain HTTP, no SDK needed)."""

    name = "anthropic"
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or os.getenv("BANKLENS_ANTHROPIC_MODEL", "claude-haiku-5-5")
        self._client = client or httpx.Client(timeout=timeout)

    def complete(self, prompt: str) -> str:
        if not self.api_key:
            raise LLMBackendError("ANTHROPIC_API_KEY is not set")
        body = {
            "model": self.model,
            "max_tokens": 300,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        try:
            response = self._client.post(self.URL, json=body, headers=headers)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMBackendError(f"Anthropic request failed: {type(exc).__name__}") from exc

        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        )
        if not text.strip():
            raise LLMBackendError("Anthropic returned an empty response")
        return text


class OllamaBackend:
    """A local model served by Ollama (https://ollama.com)."""

    name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ):
        self.model = model or os.getenv("BANKLENS_OLLAMA_MODEL", "llama3")
        self.base_url = (base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)

    def complete(self, prompt: str) -> str:
        body = {"model": self.model, "prompt": prompt, "stream": False, "format": "json"}
        try:
            response = self._client.post(f"{self.base_url}/api/generate", json=body)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMBackendError(f"Ollama request failed: {type(exc).__name__}") from exc

        text = data.get("response", "") if isinstance(data, dict) else ""
        if not text.strip():
            raise LLMBackendError("Ollama returned an empty response")
        return text


def get_backend(name: str | None = None) -> LLMBackend:
    """Pick a backend by name, defaulting to the BANKLENS_LLM_BACKEND env var, then 'rules'."""
    choice = (name or os.getenv("BANKLENS_LLM_BACKEND", "rules")).strip().lower()
    if choice == "rules":
        return RuleBasedBackend()
    if choice == "anthropic":
        return AnthropicBackend()
    if choice == "ollama":
        return OllamaBackend()
    raise ValueError(f"Unknown LLM backend '{choice}'. Use rules, anthropic or ollama.")
