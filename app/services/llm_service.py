"""LLM access behind one small interface, with structured (JSON-schema) output.

Two providers are implemented:
- Google Gemini (REST ``generateContent`` with ``responseJsonSchema``), default: has a free tier.
- Anthropic Claude (official SDK, ``output_config.format`` structured outputs).

Every response is parsed and validated with Pydantic before the rest of the app sees it.
"""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, TypeVar

import anthropic
import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.errors import LLMError
from app.schemas import LLMUsage
from app.utils.http import request_with_retries

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Claude models that accept the server-side refusal fallback (``fallbacks="default"``).
_CLAUDE_FALLBACK_MODELS = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)
# Claude models that do not accept the ``effort`` setting.
_CLAUDE_NO_EFFORT = frozenset({"claude-haiku-4-5", "claude-sonnet-4-5"})


@dataclass(slots=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int


class LLMClient(ABC):
    provider: str
    model: str

    @abstractmethod
    async def generate_json(self, system: str, prompt: str, schema: dict[str, Any]) -> LLMResult:
        """Return JSON text that conforms to ``schema``. Raise ``LLMError`` on failure."""


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, http: httpx.AsyncClient, settings: Settings) -> None:
        assert settings.gemini_api_key is not None
        self._http = http
        self._api_key = settings.gemini_api_key.get_secret_value()
        self.model = settings.gemini_model
        self._fallback_model = settings.gemini_fallback_model
        self._thinking_level = settings.gemini_thinking_level
        self._timeout = settings.llm_timeout_seconds

    async def generate_json(self, system: str, prompt: str, schema: dict[str, Any]) -> LLMResult:
        try:
            return await self._generate(self.model, system, prompt, schema)
        except LLMError as primary_error:
            if not self._fallback_model or self._fallback_model == self.model:
                raise
            logger.warning(
                "Gemini model %s failed (%s); trying %s", self.model, primary_error, self._fallback_model
            )
            return await self._generate(self._fallback_model, system, prompt, schema)

    async def _generate(self, model: str, system: str, prompt: str, schema: dict[str, Any]) -> LLMResult:
        generation_config: dict[str, Any] = {
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
        }
        if self._thinking_level:
            generation_config["thinkingConfig"] = {"thinkingLevel": self._thinking_level.upper()}
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }
        try:
            response = await request_with_retries(
                self._http,
                "POST",
                GEMINI_URL.format(model=model),
                headers={"x-goog-api-key": self._api_key},  # header, so the key never appears in URLs/logs
                json=body,
                timeout=self._timeout,
            )
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Gemini returned HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini request failed ({type(exc).__name__})") from exc

        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise LLMError(f"Gemini returned no answer ({reason})")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        if candidate.get("finishReason") not in (None, "STOP") or not text:
            raise LLMError(f"Gemini stopped early ({candidate.get('finishReason')})")

        usage = data.get("usageMetadata") or {}
        return LLMResult(
            text=text,
            model=model,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            # Thinking tokens are billed as output tokens.
            output_tokens=int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0)),
        )


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, settings: Settings) -> None:
        assert settings.anthropic_api_key is not None
        self._client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            max_retries=2,  # the SDK retries 408/409/429/5xx and connection errors itself
        )
        self.model = settings.anthropic_model
        self._effort = settings.anthropic_effort

    async def generate_json(self, system: str, prompt: str, schema: dict[str, Any]) -> LLMResult:
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if self.model not in _CLAUDE_NO_EFFORT:
            output_config["effort"] = self._effort
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": output_config,
        }
        try:
            if self.model in _CLAUDE_FALLBACK_MODELS:
                # If a safety classifier declines, the API re-runs the request on a fallback model.
                response = await self._client.beta.messages.create(
                    **request, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
                )
            else:
                response = await self._client.messages.create(**request)
        except anthropic.AuthenticationError as exc:
            raise LLMError("Anthropic rejected the API key") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Anthropic rate limit reached") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic returned HTTP {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach Anthropic") from exc

        if response.stop_reason == "refusal":
            raise LLMError("Claude declined the request")
        if response.stop_reason == "max_tokens":
            raise LLMError("Claude response was truncated")
        text = next((block.text for block in response.content if block.type == "text"), "")
        if not text:
            raise LLMError("Claude returned no text")
        return LLMResult(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


class LLMService:
    """Calls the configured LLM, validates its JSON and records token usage."""

    def __init__(self, client: LLMClient | None) -> None:
        self._client = client

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def description(self) -> str:
        return f"{self._client.provider}:{self._client.model}" if self._client else "not configured"

    async def generate(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        output_model: type[ModelT],
        usage: LLMUsage,
    ) -> ModelT:
        if self._client is None:
            raise LLMError("No LLM configured")
        usage.provider, usage.model = self._client.provider, self._client.model

        last_error: Exception | None = None
        for _attempt in range(2):  # one retry if the model returns JSON that fails validation
            result = await self._client.generate_json(system, prompt, schema)
            usage.calls += 1
            usage.model = result.model
            usage.input_tokens += result.input_tokens
            usage.output_tokens += result.output_tokens
            try:
                return output_model.model_validate(json.loads(result.text))
            except (json.JSONDecodeError, ValidationError) as exc:
                logger.warning("LLM returned invalid structured output: %s", exc)
                last_error = exc
        raise LLMError("LLM returned invalid structured output twice") from last_error


def build_llm_client(settings: Settings, http: httpx.AsyncClient) -> LLMClient | None:
    if settings.llm_provider == "anthropic" and settings.anthropic_api_key:
        return AnthropicClient(settings)
    if settings.llm_provider == "gemini" and settings.gemini_api_key:
        return GeminiClient(http, settings)
    logger.warning("No API key for LLM provider %r: using rule-based fallbacks.", settings.llm_provider)
    return None
