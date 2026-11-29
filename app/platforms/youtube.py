"""YouTube: public creator and channel profiles.

Uses the official YouTube Data API v3 when ``YOUTUBE_API_KEY`` is set (channel search plus
channel details such as the declared country). Without a key it falls back to Google search
restricted to youtube.com.
"""

from typing import Any, ClassVar

import httpx

from app.config import Settings
from app.errors import SearchError
from app.models import SearchHit
from app.platforms.base import DiscoveryPlatform, location_clause
from app.schemas import Platform, QueryUnderstanding
from app.services.search_service import SearchService
from app.utils.http import request_with_retries
from app.utils.normalizers import ProfileRef

YOUTUBE_API = "https://www.googleapis.com/youtube/v3"


class YouTubePlatform(DiscoveryPlatform):
    name: ClassVar[Platform] = Platform.YOUTUBE

    def __init__(self, http: httpx.AsyncClient, settings: Settings, search: SearchService | None) -> None:
        self._http = http
        self._api_key = settings.youtube_api_key.get_secret_value() if settings.youtube_api_key else None
        self._max_results = settings.results_per_query
        self._timeout = settings.request_timeout_seconds
        self._search = search

    def missing_settings(self) -> list[str]:
        return [] if self._api_key or self._search else ["YOUTUBE_API_KEY or a search API key"]

    async def discover(self, understanding: QueryUnderstanding) -> list[SearchHit]:
        if self._api_key:
            return await self._discover_with_api(understanding)
        return await self._discover_with_search(understanding)

    async def _discover_with_api(self, understanding: QueryUnderstanding) -> list[SearchHit]:
        keyword = (understanding.keywords or [understanding.interest])[0]
        place = (understanding.location.search_terms() or [""])[0]
        params: dict[str, Any] = {
            "part": "snippet",
            "type": "channel",
            "q": f"{keyword} {place}".strip(),
            "maxResults": self._max_results,
        }
        if understanding.location.country_code:
            params["regionCode"] = understanding.location.country_code
        search = await self._get("search", params)
        channel_ids = [
            item["id"]["channelId"] for item in search.get("items", []) if "channelId" in item.get("id", {})
        ]
        if not channel_ids:
            return []

        details = await self._get("channels", {"part": "snippet", "id": ",".join(channel_ids)})
        hits: list[SearchHit] = []
        for item in details.get("items", []):
            snippet = item.get("snippet", {})
            handle = (snippet.get("customUrl") or "").lower()
            if handle.startswith("@"):
                profile = ProfileRef(
                    Platform.YOUTUBE, f"https://www.youtube.com/{handle}", handle.lstrip("@")
                )
            else:
                profile = ProfileRef(
                    Platform.YOUTUBE, f"https://www.youtube.com/channel/{item['id']}", item["id"]
                )
            hits.append(
                SearchHit(
                    url=profile.url,
                    title=snippet.get("title", ""),
                    snippet=(snippet.get("description") or "")[:600],
                    discovered_via=self.name,
                    profile=profile,
                    country_code=snippet.get("country"),
                )
            )
        return hits

    async def _get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await request_with_retries(
                self._http,
                "GET",
                f"{YOUTUBE_API}/{endpoint}",
                params=params,
                # Sent as a header (supported by all Google APIs) so the key never appears in URLs/logs.
                headers={"x-goog-api-key": self._api_key or ""},
                timeout=self._timeout,
            )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 403:
                raise SearchError("YouTube API key rejected or daily quota exceeded.") from exc
            raise SearchError(f"YouTube API returned HTTP {status}.") from exc
        except httpx.HTTPError as exc:
            raise SearchError(f"Could not reach the YouTube API ({type(exc).__name__}).") from exc
        return response.json()

    async def _discover_with_search(self, understanding: QueryUnderstanding) -> list[SearchHit]:
        assert self._search is not None
        keyword = (understanding.keywords or [understanding.interest])[0]
        query = f'site:youtube.com "{keyword}" {location_clause(understanding)}'
        results = await self._search.search(" ".join(query.split()), understanding.location.country_code)
        return [
            SearchHit(url=r.url, title=r.title, snippet=r.snippet, discovered_via=self.name) for r in results
        ]
