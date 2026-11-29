"""End-to-end tests of the discovery pipeline and the HTTP API (all external calls faked)."""

import json
from collections.abc import Iterator
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import DiscoveryUnavailableError, InvalidQueryError, SearchError
from app.main import app, get_prospect_service
from app.models import SearchHit
from app.platforms.base import DiscoveryPlatform
from app.schemas import Platform, ProspectDiscoveryResponse, QueryUnderstanding
from app.services.llm_service import LLMService
from app.services.profile_extractor import SafePageFetcher, WebsiteEnricher
from app.services.prospect_service import ProspectService
from app.services.query_service import QueryService
from app.services.relevance_service import RelevanceService
from app.utils.cache import TTLCache
from tests.conftest import ScriptedLLM

QUERY = "Football lovers in Washington DC in USA"

UNDERSTANDING = {
    "is_prospect_query": True,
    "rejection_reason": None,
    "interest": "Football",
    "audience": "Football lovers",
    "target_type": "individual",
    "keywords": ["football", "soccer"],
    "city": "Washington DC",
    "state": "District of Columbia",
    "country": "USA",
    "country_code": "US",
}


class FakePlatform(DiscoveryPlatform):
    name: ClassVar[Platform] = Platform.GOOGLE

    def __init__(
        self,
        platform: Platform,
        hits: list[SearchHit] | None = None,
        error: Exception | None = None,
        missing: list[str] | None = None,
    ) -> None:
        self.name = platform  # type: ignore[misc]
        self._hits = hits or []
        self._error = error
        self._missing = missing or []

    def missing_settings(self) -> list[str]:
        return self._missing

    async def discover(self, understanding: QueryUnderstanding) -> list[SearchHit]:
        if self._error:
            raise self._error
        return self._hits


def llm_responder(system: str, prompt: str) -> dict:
    if "structured search parameters" in system:
        return UNDERSTANDING
    candidates = json.loads(prompt)["candidates"]
    verdicts = []
    for c in candidates:
        text = f"{c['title']} {c['snippet']}"
        verdicts.append(
            {
                "id": c["id"],
                "is_profile": True,
                "profile_kind": "individual",
                "name": "Jane Doe" if "Jane" in text else None,
                "location": None,
                "interest_match": "yes" if ("soccer" in text.lower() or "football" in text.lower()) else "no",
                "location_match": "yes" if "Washington DC" in text else "unclear",
                "evidence": "DC soccer fan" if "DC soccer fan" in text else None,
            }
        )
    return {"assessments": verdicts}


def jane_hits() -> list[SearchHit]:
    return [
        SearchHit(
            "https://www.instagram.com/janedoe/",
            "Jane Doe (@janedoe) • Instagram photos and videos",
            "DC soccer fan. Washington DC. jane.doe@gmail.com",
            Platform.INSTAGRAM,
        ),
    ]


def build_service(platforms: list[DiscoveryPlatform], llm: ScriptedLLM | None = None) -> ProspectService:
    settings = Settings(_env_file=None, max_pages_to_fetch=0)
    llm_service = LLMService(llm or ScriptedLLM(llm_responder))
    return ProspectService(
        query_service=QueryService(llm_service, TTLCache(3600, 10)),
        platforms=platforms,
        enricher=WebsiteEnricher(SafePageFetcher(None, settings), settings),  # type: ignore[arg-type]
        relevance=RelevanceService(llm_service, 25),
        platform_timeout=5,
        max_prospects=25,
        response_cache=TTLCache(3600, 10),
    )


async def test_pipeline_consolidates_profiles_and_isolates_platform_failures() -> None:
    x_hits = [
        SearchHit(
            "https://x.com/janedoe/status/1",
            "Jane Doe (@janedoe) / X",
            "DC soccer fan in Washington DC",
            Platform.X,
        ),
        SearchHit(
            "https://x.com/randombaker", "Bob (@randombaker) / X", "I bake bread in Washington DC", Platform.X
        ),
    ]
    service = build_service(
        [
            FakePlatform(Platform.INSTAGRAM, jane_hits()),
            FakePlatform(Platform.X, x_hits),
            FakePlatform(
                Platform.LINKEDIN, error=SearchError("Search API rate limit reached; try again shortly.")
            ),
            FakePlatform(Platform.THREADS, missing=["SERPER_API_KEY"]),
        ]
    )

    response = await service.discover(QUERY)

    assert response.success is True
    assert response.total_prospects == 1  # the baker is irrelevant; Jane's two profiles are merged
    jane = response.prospects[0]
    assert jane.name == "Jane Doe"
    assert jane.location == "Washington DC, District of Columbia, USA"
    assert [link.model_dump() for link in jane.social_link] == [
        {"platform": "Instagram", "link": "https://www.instagram.com/janedoe/"},
        {"platform": "X", "link": "https://x.com/janedoe"},
        {"platform": "Email", "link": "mailto:jane.doe@gmail.com"},
    ]
    assert jane.relevance.status == "confirmed"
    assert jane.relevance.evidence == ["DC soccer fan"]

    reports = {r.platform: r for r in response.platforms}
    assert reports["Instagram"].status == "ok" and reports["Instagram"].results == 1
    assert reports["LinkedIn"].status == "failed" and "rate limit" in (reports["LinkedIn"].error or "")
    assert reports["Threads"].status == "skipped"
    assert response.understanding.location.state == "District of Columbia"
    assert response.meta.llm.calls == 2


async def test_repeated_query_is_served_from_cache() -> None:
    llm = ScriptedLLM(llm_responder)
    service = build_service([FakePlatform(Platform.INSTAGRAM, jane_hits())], llm)
    await service.discover(QUERY)
    cached = await service.discover(QUERY.upper())
    assert cached.meta.cached is True
    assert cached.query == QUERY.upper()
    assert len(llm.calls) == 2  # no new LLM calls for the cached request


async def test_no_working_platform_raises_unavailable() -> None:
    service = build_service([FakePlatform(Platform.INSTAGRAM, missing=["SERPER_API_KEY"])])
    with pytest.raises(DiscoveryUnavailableError, match="SERPER_API_KEY"):
        await service.discover(QUERY)


async def test_output_never_contains_duplicates_or_empty_names() -> None:
    hits = jane_hits() * 3
    service = build_service([FakePlatform(Platform.INSTAGRAM, hits), FakePlatform(Platform.WHATSAPP, hits)])
    response = await service.discover(QUERY)
    assert response.total_prospects == 1
    links = [(link.platform, link.link) for link in response.prospects[0].social_link]
    assert len(links) == len(set(links))


# ------------------------------------------------------------------------------- API


class StubService:
    def __init__(self, result: ProspectDiscoveryResponse | Exception) -> None:
        self.result = result

    async def discover(self, query: str) -> ProspectDiscoveryResponse:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def stub() -> StubService:
    return StubService(InvalidQueryError("not used"))


@pytest.fixture
def client(stub: StubService, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    monkeypatch.setenv("SERPER_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    from app.config import get_settings

    get_settings.cache_clear()
    app.dependency_overrides[get_prospect_service] = lambda: stub
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    get_settings.cache_clear()


async def _real_response() -> ProspectDiscoveryResponse:
    return await build_service([FakePlatform(Platform.INSTAGRAM, jane_hits())]).discover(QUERY)


def test_endpoint_returns_structured_prospects(client: TestClient, stub: StubService) -> None:
    import asyncio

    stub.result = asyncio.run(_real_response())
    response = client.post("/prospect-discovery", json={"query": QUERY})

    assert response.status_code == 200
    body = response.json()
    assert list(body)[:4] == ["success", "query", "total_prospects", "prospects"]
    assert body["prospects"][0]["name"] == "Jane Doe"
    assert isinstance(body["prospects"][0]["social_link"], list)
    assert all(set(link) == {"platform", "link"} for link in body["prospects"][0]["social_link"])


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "Field required"),
        ({"query": "ab"}, "at least 3"),
        ({"query": "x" * 301}, "at most 300"),
        ({"query": "https://example.com"}, "not be a URL"),
        ({"query": "12345 !!!"}, "must contain words"),
        ({"query": 42}, "valid string"),
    ],
)
def test_invalid_input_returns_422(client: TestClient, payload: dict, message: str) -> None:
    response = client.post("/prospect-discovery", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "validation_error"
    assert message in body["error"]["details"][0]["message"]


def test_non_prospect_query_returns_422(client: TestClient, stub: StubService) -> None:
    stub.result = InvalidQueryError("This is a general question, not a prospect search.")
    response = client.post("/prospect-discovery", json={"query": "What is the capital of France"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_query"


def test_unavailable_sources_return_503(client: TestClient, stub: StubService) -> None:
    stub.result = DiscoveryUnavailableError("No discovery source is available")
    response = client.post("/prospect-discovery", json={"query": QUERY})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "discovery_unavailable"


def test_unexpected_errors_do_not_leak_details(client: TestClient, stub: StubService) -> None:
    stub.result = RuntimeError("secret internal stack detail")
    no_raise = TestClient(app, raise_server_exceptions=False)
    response = no_raise.post("/prospect-discovery", json={"query": QUERY})
    assert response.status_code == 500
    assert "secret" not in response.text


def test_rate_limit_returns_429_with_retry_after(client: TestClient, stub: StubService) -> None:
    stub.result = DiscoveryUnavailableError("x")
    statuses = [client.post("/prospect-discovery", json={"query": QUERY}).status_code for _ in range(4)]
    assert statuses == [503, 503, 503, 429]
    limited = client.post("/prospect-discovery", json={"query": QUERY})
    assert limited.json()["error"]["code"] == "rate_limited"
    assert int(limited.headers["Retry-After"]) >= 1


def test_health_and_root(client: TestClient) -> None:
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert set(health["platforms"]) == {
        "Google",
        "LinkedIn",
        "X",
        "YouTube",
        "Instagram",
        "WhatsApp",
        "Facebook",
        "Email",
        "Threads",
    }
    assert "key" not in json.dumps(health).lower().replace("api_key", "")
    assert client.get("/").json()["endpoint"] == "POST /prospect-discovery"
    assert client.get("/missing").json()["error"]["code"] == "http_error"
