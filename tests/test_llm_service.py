import json
from types import SimpleNamespace

import httpx
import pytest
import respx
from pydantic import BaseModel

from app.config import Settings
from app.errors import LLMError
from app.schemas import LLMUsage
from app.services.llm_service import GEMINI_URL, AnthropicClient, GeminiClient, LLMService

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


class Answer(BaseModel):
    ok: bool


def gemini_response(text: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 5, "thoughtsTokenCount": 3},
    }


def gemini_settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, gemini_api_key="test-key", **overrides)


@respx.mock
async def test_gemini_sends_schema_and_parses_answer() -> None:
    route = respx.post(GEMINI_URL.format(model="gemini-3.5-flash-lite")).mock(
        return_value=httpx.Response(200, json=gemini_response('{"ok": true}'))
    )
    async with httpx.AsyncClient() as http:
        service = LLMService(GeminiClient(http, gemini_settings()))
        usage = LLMUsage()
        answer = await service.generate(
            system="s", prompt="p", schema=SCHEMA, output_model=Answer, usage=usage
        )

    assert answer.ok is True
    request = route.calls.last.request
    body = json.loads(request.content)
    assert request.headers["x-goog-api-key"] == "test-key"
    assert "key=" not in str(request.url)  # the key is never put in the URL
    assert body["generationConfig"]["responseJsonSchema"] == SCHEMA
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert usage.input_tokens == 40 and usage.output_tokens == 8  # thinking tokens counted as output


@respx.mock
async def test_gemini_falls_back_to_second_model() -> None:
    respx.post(GEMINI_URL.format(model="gemini-3.5-flash-lite")).mock(return_value=httpx.Response(400))
    fallback = respx.post(GEMINI_URL.format(model="gemini-3.1-flash-lite")).mock(
        return_value=httpx.Response(200, json=gemini_response('{"ok": false}'))
    )
    async with httpx.AsyncClient() as http:
        result = await GeminiClient(http, gemini_settings()).generate_json("s", "p", SCHEMA)
    assert fallback.called
    assert result.model == "gemini-3.1-flash-lite"


@respx.mock
async def test_gemini_blocked_answer_raises() -> None:
    respx.post(GEMINI_URL.format(model="m")).mock(
        return_value=httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    )
    async with httpx.AsyncClient() as http:
        client = GeminiClient(http, gemini_settings(gemini_model="m", gemini_fallback_model=None))
        with pytest.raises(LLMError, match="SAFETY"):
            await client.generate_json("s", "p", SCHEMA)


async def test_service_without_llm_raises() -> None:
    service = LLMService(None)
    assert not service.available
    with pytest.raises(LLMError):
        await service.generate(system="s", prompt="p", schema=SCHEMA, output_model=Answer, usage=LLMUsage())


def _claude_message(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=12, output_tokens=4),
    )


async def test_anthropic_client_uses_structured_output_and_fallbacks() -> None:
    client = AnthropicClient(
        Settings(_env_file=None, anthropic_api_key="k", anthropic_model="claude-opus-5-5")
    )
    captured: dict = {}

    async def fake_create(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return _claude_message('{"ok": true}')

    client._client.beta.messages.create = fake_create  # type: ignore[method-assign]
    result = await client.generate_json("system", "prompt", SCHEMA)

    assert json.loads(result.text) == {"ok": True}
    assert captured["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert captured["fallbacks"] == "default"
    assert captured["betas"] == ["server-side-fallback-2026-07-01"]


async def test_anthropic_refusal_raises() -> None:
    client = AnthropicClient(
        Settings(_env_file=None, anthropic_api_key="k", anthropic_model="claude-haiku-5-5")
    )

    async def fake_create(**kwargs: object) -> SimpleNamespace:
        assert "fallbacks" not in kwargs  # Haiku has no server-side fallback
        return _claude_message("", stop_reason="refusal")

    client._client.messages.create = fake_create  # type: ignore[method-assign]
    with pytest.raises(LLMError, match="declined"):
        await client.generate_json("s", "p", SCHEMA)
