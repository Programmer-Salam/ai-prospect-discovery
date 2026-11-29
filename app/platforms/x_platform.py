"""X (formerly Twitter): public user profiles.

The X API's user search requires a paid plan, so public profiles are discovered through
Google search; post URLs are resolved to their author's profile.
"""

from typing import ClassVar

from app.platforms.base import SearchBackedPlatform, interest_clause, location_clause
from app.schemas import Platform, QueryUnderstanding


class XPlatform(SearchBackedPlatform):
    name: ClassVar[Platform] = Platform.X

    def build_query(self, understanding: QueryUnderstanding) -> str:
        return (
            f"(site:x.com OR site:twitter.com) {interest_clause(understanding)} "
            f"{location_clause(understanding)}"
        )
