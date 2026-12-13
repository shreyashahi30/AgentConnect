"""LLM provider adapters.

* ``OllamaProvider`` (default) - local Ollama server, e.g. ``qwen2.5:3b``.
* ``OpenAICompatibleProvider`` - any OpenAI-compatible server: local (LM Studio,
  llama.cpp, vLLM) or hosted with a key (e.g. Groq free tier).
* ``MockProvider`` - deterministic responses for automated tests.
* ``DisabledProvider`` - LLM switched off.

Callers must check ``available()``; when False they use the clearly-labelled
template fallback (see agent_runtime) and never claim an LLM produced the text.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

import httpx

from backend.config import get_settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str


class LLMProvider:
    name = "base"
    model = ""

    def available(self) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def chat(self, messages: list[dict], *, json_mode: bool = True) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError

    def status(self) -> dict:
        return {"provider": self.name, "model": self.model, "available": self.available()}


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._avail_cache: tuple[float, bool, str] = (0.0, False, "")

    def available(self) -> bool:
        ts, ok, _ = self._avail_cache
        if time.monotonic() - ts < 30:
            return ok
        detail = ""
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            names = {m.get("name", "") for m in r.json().get("models", [])}
            ok = r.status_code == 200 and (self.model in names or f"{self.model}:latest" in names)
            if r.status_code == 200 and not ok:
                detail = f"model '{self.model}' not pulled (run: ollama pull {self.model})"
        except Exception as exc:
            ok, detail = False, f"Ollama not reachable at {self.base_url} ({type(exc).__name__})"
        self._avail_cache = (time.monotonic(), ok, detail)
        return ok

    def status(self) -> dict:
        ok = self.available()
        return {"provider": self.name, "model": self.model, "available": ok, "detail": self._avail_cache[2]}

    def chat(self, messages: list[dict], *, json_mode: bool = True) -> LLMResponse:
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": 0.4, "num_predict": 300}}
        if json_mode:
            body["format"] = "json"
        try:
            r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
            return LLMResponse(r.json()["message"]["content"], self.model, self.name)
        except Exception as exc:
            self._avail_cache = (time.monotonic(), False, f"last call failed: {type(exc).__name__}")
            raise LLMError(f"Ollama call failed: {exc}") from exc


class OpenAICompatibleProvider(LLMProvider):
    """Any OpenAI-compatible server: local (LM Studio, llama.cpp, vLLM) or hosted (e.g. Groq)."""

    name = "openai_compatible"

    def __init__(self, base_url: str, model: str, timeout: float, api_key: str = "", max_tokens: int = 800):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._avail_cache: tuple[float, bool, str] = (0.0, False, "")

    def available(self) -> bool:
        ts, ok, _ = self._avail_cache
        if ts and time.monotonic() - ts < 30:
            return ok
        detail = ""
        try:
            r = httpx.get(f"{self.base_url}/models", headers=self._headers, timeout=5.0)
            ok = r.status_code == 200
            if r.status_code in (401, 403):
                detail = "API key missing or rejected (check OPENAI_COMPATIBLE_API_KEY)"
            elif not ok:
                detail = f"/models returned HTTP {r.status_code}"
            else:
                ids = {m.get("id", "") for m in r.json().get("data", [])}
                if ids and self.model not in ids:
                    ok, detail = False, f"model '{self.model}' not offered by {self.base_url}"
        except Exception as exc:
            ok, detail = False, f"not reachable at {self.base_url} ({type(exc).__name__})"
        self._avail_cache = (time.monotonic(), ok, detail)
        return ok

    def status(self) -> dict:
        ok = self.available()
        return {"provider": self.name, "model": self.model, "available": ok, "detail": self._avail_cache[2]}

    def chat(self, messages: list[dict], *, json_mode: bool = True) -> LLMResponse:
        body = {"model": self.model, "messages": messages, "temperature": 0.4, "max_tokens": self.max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers,
                           timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"].get("content") or ""
            if not content.strip():
                raise LLMError("empty completion (raise LLM_MAX_TOKENS for reasoning models)")
            return LLMResponse(content, self.model, self.name)
        except LLMError:
            raise
        except Exception as exc:
            detail = f"last call failed: {type(exc).__name__}"
            if isinstance(exc, httpx.HTTPStatusError):
                detail = f"last call failed: HTTP {exc.response.status_code}"
            self._avail_cache = (time.monotonic(), False, detail)
            raise LLMError(f"OpenAI-compatible call failed: {exc}") from exc


class MockProvider(LLMProvider):
    """Test double. ``responder(messages) -> str`` returns the raw model text."""

    name = "mock"

    def __init__(self, responder: Callable[[list[dict]], str], model: str = "mock-llm", is_available: bool = True):
        self.responder = responder
        self.model = model
        self.is_available = is_available
        self.calls: list[list[dict]] = []

    def available(self) -> bool:
        return self.is_available

    def chat(self, messages: list[dict], *, json_mode: bool = True) -> LLMResponse:
        self.calls.append(messages)
        if not self.is_available:
            raise LLMError("mock unavailable")
        return LLMResponse(self.responder(messages), self.model, self.name)


class DisabledProvider(LLMProvider):
    name = "disabled"

    def available(self) -> bool:
        return False

    def chat(self, messages: list[dict], *, json_mode: bool = True) -> LLMResponse:
        raise LLMError("LLM disabled")


_provider: LLMProvider | None = None


def get_llm_provider() -> LLMProvider:
    global _provider
    if _provider is None:
        s = get_settings()
        if s.llm_provider == "ollama":
            _provider = OllamaProvider(s.ollama_base_url, s.ollama_model, s.llm_timeout_seconds)
        elif s.llm_provider == "openai_compatible":
            _provider = OpenAICompatibleProvider(s.openai_compatible_base_url, s.openai_compatible_model,
                                                 s.llm_timeout_seconds, s.openai_compatible_api_key,
                                                 s.llm_max_tokens)
        else:
            _provider = DisabledProvider()
    return _provider


def set_llm_provider(provider: LLMProvider | None) -> None:
    """Inject a provider (tests) or reset to configuration (None)."""
    global _provider
    _provider = provider
