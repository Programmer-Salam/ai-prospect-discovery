"""Google: publicly indexed personal and business websites.

Google is a discovery source: results that are articles, lists or directories are filtered
out later, so only the actual websites of people or businesses become prospects.
"""

from typing import ClassVar

from app.platforms.base import SearchBackedPlatform, interest_clause, location_clause
from app.schemas import Platform, QueryUnderstanding

# Social sites have their own platform modules, so they are excluded here.
_EXCLUDED_SITES = (
    "instagram.com",
    "facebook.com",
    "linkedin.com",
    "x.com",
    "twitter.com",
    "youtube.com",
    "threads.net",
    "threads.com",
    "wikipedia.org",
)


class GooglePlatform(SearchBackedPlatform):
    name: ClassVar[Platform] = Platform.GOOGLE

    def build_query(self, understanding: QueryUnderstanding) -> str:
        exclusions = " ".join(f"-site:{site}" for site in _EXCLUDED_SITES)
        return f"{interest_clause(understanding)} {location_clause(understanding)} {exclusions}"
