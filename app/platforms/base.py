"""Contract for discovery platforms.

Each supported platform is an independent module implementing ``DiscoveryPlatform``. The
pipeline only talks to this interface, so a new platform is added by writing one class and
registering it in ``app/platforms/__init__.py`` (Strategy pattern, Open/Closed principle).
"""

from abc import ABC, abstractmethod
from typing import ClassVar

from app.models import SearchHit
from app.schemas import Platform, QueryUnderstanding
from app.services.search_service import SearchService

MAX_KEYWORDS_PER_QUERY = 3


def _quoted(term: str) -> str:
    return '"' + term.replace('"', "") + '"'


def interest_clause(understanding: QueryUnderstanding) -> str:
    """``("football" OR "soccer" OR "NFL")`` built from the extracted keywords."""
    keywords = understanding.keywords[:MAX_KEYWORDS_PER_QUERY] or [understanding.interest]
    quoted = [_quoted(keyword) for keyword in keywords]
    return quoted[0] if len(quoted) == 1 else "(" + " OR ".join(quoted) + ")"


def location_clause(understanding: QueryUnderstanding) -> str:
    """Most specific place: city (or its state/region as an alternative), else country."""
    location = understanding.location
    local = [term for term in (location.city, location.state) if term]
    terms = local or ([location.country] if location.country else [])
    if not terms:
        return ""
    quoted = [_quoted(term) for term in terms]
    return quoted[0] if len(quoted) == 1 else "(" + " OR ".join(quoted) + ")"


class DiscoveryPlatform(ABC):
    name: ClassVar[Platform]

    def missing_settings(self) -> list[str]:
        """Environment variables this platform needs but are not set (empty list = ready)."""
        return []

    @abstractmethod
    async def discover(self, understanding: QueryUnderstanding) -> list[SearchHit]:
        """Return raw public results. Raise ``SearchError`` on failure."""


class SearchBackedPlatform(DiscoveryPlatform):
    """Discovers a platform's public profiles through Google search operators (``site:``).

    LinkedIn, Instagram, Facebook, X and Threads offer no public people-search API to third
    parties, so their publicly indexed profiles are found through an authorized search API
    instead of scraping the platforms themselves.
    """

    def __init__(self, search: SearchService | None) -> None:
        self._search = search

    def missing_settings(self) -> list[str]:
        return [] if self._search else ["SERPER_API_KEY or SERPAPI_API_KEY"]

    @abstractmethod
    def build_query(self, understanding: QueryUnderstanding) -> str: ...

    async def discover(self, understanding: QueryUnderstanding) -> list[SearchHit]:
        assert self._search is not None
        query = " ".join(self.build_query(understanding).split())
        results = await self._search.search(query, understanding.location.country_code)
        return [
            SearchHit(url=result.url, title=result.title, snippet=result.snippet, discovered_via=self.name)
            for result in results
        ]
