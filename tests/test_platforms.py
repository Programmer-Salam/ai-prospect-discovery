import json

import httpx
import pytest
import respx

from app.config import Settings
from app.errors import SearchError
from app.platforms import build_platforms
from app.platforms.youtube import YOUTUBE_API, YouTubePlatform
from app.schemas import Platform
from app.services.search_service import SERPAPI_URL, SERPER_URL, SearchService, WebResult
from app.utils.cache import TTLCache
from tests.conftest import football_dc

SERPER_BODY = {
    "organic": [
        {
            "title": "Jane Doe (@janedoe) • Instagram",
            "link": "https://www.instagram.com/janedoe/",
            "snippet": "DC soccer",
        },
        {"title": "No link"},
    ]
}


def search_service(http: httpx.AsyncClient) -> SearchService:
    return SearchService(http, Settings(_env_file=None, serper_api_key="serper-key"), TTLCache(3600, 10))


@respx.mock
async def test_serper_request_and_caching() -> None:
    route = respx.post(SERPER_URL).mock(return_value=httpx.Response(200, json=SERPER_BODY))
    async with httpx.AsyncClient() as http:
        service = search_service(http)
        first = await service.search('site:instagram.com "football"', "US")
        second = await service.search('site:instagram.com "football"', "US")

    assert first == second and len(first) == 1
    assert route.call_count == 1  # second call served from cache
    request = route.calls.last.request
    assert request.headers["X-API-KEY"] == "serper-key"
    assert json.loads(request.content) == {
        "q": 'site:instagram.com "football"',
        "num": 10,
        "hl": "en",
        "gl": "us",
    }


@respx.mock
@pytest.mark.parametrize(("status", "message"), [(401, "API key"), (429, "rate limit"), (500, "HTTP 500")])
async def test_serper_errors_become_search_errors(status: int, message: str) -> None:
    respx.post(SERPER_URL).mock(return_value=httpx.Response(status))
    async with httpx.AsyncClient() as http:
        service = search_service(http)
        with pytest.raises(SearchError, match=message):
            await service.search("q")


def test_platform_queries_use_site_filters_keywords_and_location() -> None:
    queries = {
        p.name: p.build_query(football_dc())
        for p in build_platforms(httpx.AsyncClient(), Settings(_env_file=None), None)
        if hasattr(p, "build_query")
    }
    location = '("Washington DC" OR "District of Columbia")'
    assert queries[Platform.INSTAGRAM] == f'site:instagram.com ("football" OR "soccer") {location}'
    assert queries[Platform.LINKEDIN].startswith("site:linkedin.com/in ")  # individuals -> /in/ profiles
    assert "(site:x.com OR site:twitter.com)" in queries[Platform.X]
    assert "-site:instagram.com" in queries[Platform.GOOGLE]
    assert '"wa.me"' in queries[Platform.WHATSAPP]
    assert "site:threads.com" in queries[Platform.THREADS]
    assert "-inurl:groups" in queries[Platform.FACEBOOK]
    assert '"email"' in queries[Platform.EMAIL]
    assert len(queries) == 8


def test_all_nine_platforms_are_registered_and_report_missing_keys() -> None:
    platforms = build_platforms(httpx.AsyncClient(), Settings(_env_file=None), None)
    assert [p.name.value for p in platforms] == [
        "Google",
        "LinkedIn",
        "X",
        "YouTube",
        "Instagram",
        "WhatsApp",
        "Facebook",
        "Email",
        "Threads",
    ]
    assert all(p.missing_settings() for p in platforms)


@respx.mock
async def test_youtube_official_api_returns_canonical_channels() -> None:
    respx.get(f"{YOUTUBE_API}/search").mock(
        return_value=httpx.Response(
            200, json={"items": [{"id": {"channelId": "UC1"}}, {"id": {"videoId": "v"}}]}
        )
    )
    channels = respx.get(f"{YOUTUBE_API}/channels").mock(
        return_value=httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "UC1",
                        "snippet": {
                            "title": "DC Soccer Talk",
                            "description": "Football in DC",
                            "customUrl": "@DCSoccerTalk",
                            "country": "US",
                        },
                    }
                ]
            },
        )
    )
    async with httpx.AsyncClient() as http:
        platform = YouTubePlatform(http, Settings(_env_file=None, youtube_api_key="yt-key"), None)
        hits = await platform.discover(football_dc())

    assert channels.calls.last.request.headers["x-goog-api-key"] == "yt-key"
    assert "key=" not in str(channels.calls.last.request.url)
    assert len(hits) == 1
    hit = hits[0]
    assert hit.profile is not None and hit.profile.url == "https://www.youtube.com/@dcsoccertalk"
    assert hit.country_code == "US"


@respx.mock
async def test_youtube_quota_error_is_reported() -> None:
    respx.get(f"{YOUTUBE_API}/search").mock(return_value=httpx.Response(403))
    async with httpx.AsyncClient() as http:
        platform = YouTubePlatform(http, Settings(_env_file=None, youtube_api_key="yt"), None)
        with pytest.raises(SearchError, match="quota"):
            await platform.discover(football_dc())


@respx.mock
async def test_serpapi_provider_is_used_when_only_its_key_is_set() -> None:
    route = respx.get(SERPAPI_URL).mock(
        return_value=httpx.Response(
            200,
            json={"organic_results": [{"title": "Jane", "link": "https://x.com/jane", "snippet": "DC fan"}]},
        )
    )
    async with httpx.AsyncClient() as http:
        service = SearchService(http, Settings(_env_file=None, serpapi_api_key="sa-key"), TTLCache(3600, 10))
        results = await service.search("football", "US")

    assert service.provider == "serpapi"
    assert results == [WebResult(title="Jane", url="https://x.com/jane", snippet="DC fan")]
    params = route.calls.last.request.url.params
    assert params["engine"] == "google" and params["gl"] == "us" and params["api_key"] == "sa-key"


@respx.mock
async def test_serpapi_error_payload_and_empty_results() -> None:
    respx.get(SERPAPI_URL).mock(
        side_effect=[
            httpx.Response(200, json={"error": "Your account has run out of searches."}),
            httpx.Response(200, json={"error": "Google hasn't returned any results for this query."}),
        ]
    )
    async with httpx.AsyncClient() as http:
        service = SearchService(http, Settings(_env_file=None, serpapi_api_key="k"), TTLCache(0, 10))
        with pytest.raises(SearchError, match="run out"):
            await service.search("a")
        assert await service.search("b") == []
