"""Shared test helpers. No test calls a real external API."""

import json
from typing import Any

from app.schemas import Location, Platform, QueryUnderstanding
from app.services.llm_service import LLMClient, LLMResult
from app.utils.normalizers import ProfileRef


def football_dc() -> QueryUnderstanding:
    return QueryUnderstanding(
        interest="Football",
        audience="Football lovers",
        location=Location(
            city="Washington DC", state="District of Columbia", country="USA", country_code="US"
        ),
        target_type="individual",
        keywords=["football", "soccer"],
    )


def profile(platform: Platform, url: str, handle: str | None = None) -> ProfileRef:
    return ProfileRef(platform, url, handle)


class ScriptedLLM(LLMClient):
    """Fake LLM client: answers with a function of (system prompt, user prompt)."""

    provider = "fake"
    model = "fake-model"

    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

    async def generate_json(self, system: str, prompt: str, schema: dict[str, Any]) -> LLMResult:
        self.calls.append({"system": system, "prompt": prompt, "schema": schema})
        answer = self._responder(system, prompt)
        if isinstance(answer, Exception):
            raise answer
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return LLMResult(text=text, model=self.model, input_tokens=100, output_tokens=50)
