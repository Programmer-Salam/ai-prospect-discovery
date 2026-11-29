"""Google web search through an authorized Google SERP API.

Google's own Custom Search JSON API is closed to new customers (and is discontinued on
2027-01-01), so Google results are obtained through one of two SERP API providers:

- Serper.dev  (``SERPER_API_KEY``)  - preferred when configured
- SerpApi     (``SERPAPI_API_KEY``) - alternative with a free monthly plan

Results are cached and the number of simultaneous calls is limited to respect rate limits.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings
from app.errors import SearchError
from app.utils.cache import TTLCache
from app.utils.http import request_with_retries

logger = logging.getLogger(__name__)

SERPER_URL = "https://google.serper.dev/search"
SERPAPI_URL = "https://serpapi.com/search.json"


@dataclass(frozen=True, slots=True)
class WebResult:
    title: str
    url: str
    snippet: str


class SearchService:
    def __init__(self, http: httpx.AsyncClient, settings: Settings, cache: TTLCache[list[WebResult]]) -> None:
        if settings.serper_api_key:
            self.provider, self._api_key = "serper", settings.serper_api_key.get_secret_value()
        elif settings.serpapi_api_key:
            self.provider, self._api_key = "serpapi", settings.serpapi_api_key.get_secret_value()
        else:
            raise ValueError("SearchService needs SERPER_API_KEY or SERPAPI_API_KEY")
        self._http = http
        self._num = settings.results_per_query
        self._timeout = settings.request_timeout_seconds
        self._cache = cache
        self._semaphore = asyncio.Semaphore(settings.search_concurrency)

    async def search(self, query: str, country_code: str | None = None) -> list[WebResult]:
        gl = (country_code or "").lower() or None
        key = (self.provider, query, gl, self._num)
        if (cached := self._cache.get(key)) is not None:
            return cached

        async with self._semaphore:
            try:
                if self.provider == "serper":
                    items = await self._search_serper(query, gl)
                else:
                    items = await self._search_serpapi(query, gl)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in (401, 403):
                    raise SearchError("Search API rejected the API key or has no credits left.") from exc
                if status == 429:
                    raise SearchError("Search API rate limit reached; try again shortly.") from exc
                raise SearchError(f"Search API returned HTTP {status}.") from exc
            except httpx.TimeoutException as exc:
                raise SearchError("Search API did not respond in time.") from exc
            except httpx.HTTPError as exc:
                raise SearchError(f"Could not reach the search API ({type(exc).__name__}).") from exc

        results = [
            WebResult(title=item.get("title", ""), url=item["link"], snippet=item.get("snippet", ""))
            for item in items
            if item.get("link")
        ]
        logger.info("Search (%s) %r returned %d results", self.provider, query, len(results))
        self._cache.set(key, results)
        return results

    async def _search_serper(self, query: str, gl: str | None) -> list[dict[str, Any]]:
        body: dict[str, Any] = {"q": query, "num": self._num, "hl": "en"}
        if gl:
            body["gl"] = gl
        response = await request_with_retries(
            self._http,
            "POST",
            SERPER_URL,
            headers={"X-API-KEY": self._api_key},
            json=body,
            timeout=self._timeout,
        )
        return response.json().get("organic", [])

    async def _search_serpapi(self, query: str, gl: str | None) -> list[dict[str, Any]]:
        # SerpApi only accepts the key as a query parameter; httpx request logging is disabled
        # in app.main and retries log the URL without its query string, so it never reaches logs.
        params: dict[str, Any] = {
            "engine": "google",
            "q": query,
            "num": self._num,
            "hl": "en",
            "api_key": self._api_key,
        }
        if gl:
            params["gl"] = gl
        response = await request_with_retries(
            self._http, "GET", SERPAPI_URL, params=params, timeout=self._timeout
        )
        data = response.json()
        error = str(data.get("error") or "")
        if error and "hasn't returned any results" not in error:
            raise SearchError(f"Search API error: {error[:120]}")
        return data.get("organic_results", [])
