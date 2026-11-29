"""Instagram: public profiles.

The Instagram Graph API cannot search other users, so publicly indexed profiles are
discovered through Google search. Private accounts are never accessed.
"""

from typing import ClassVar

from app.platforms.base import SearchBackedPlatform, interest_clause, location_clause
from app.schemas import Platform, QueryUnderstanding


class InstagramPlatform(SearchBackedPlatform):
    name: ClassVar[Platform] = Platform.INSTAGRAM

    def build_query(self, understanding: QueryUnderstanding) -> str:
        return f"site:instagram.com {interest_clause(understanding)} {location_clause(understanding)}"
