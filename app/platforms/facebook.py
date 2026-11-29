"""Facebook: public profiles and pages (groups, posts and events are excluded).

The Graph API does not allow searching people or pages for this use case, so publicly
indexed profiles and pages are discovered through Google search.
"""

from typing import ClassVar

from app.platforms.base import SearchBackedPlatform, interest_clause, location_clause
from app.schemas import Platform, QueryUnderstanding


class FacebookPlatform(SearchBackedPlatform):
    name: ClassVar[Platform] = Platform.FACEBOOK

    def build_query(self, understanding: QueryUnderstanding) -> str:
        return (
            f"site:facebook.com {interest_clause(understanding)} {location_clause(understanding)} "
            "-inurl:groups -inurl:events -inurl:posts"
        )
