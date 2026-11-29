"""LinkedIn: public professional profiles (``/in/``) and company pages (``/company/``).

LinkedIn has no public people-search API for third parties, so publicly indexed profiles
are discovered through Google search. LinkedIn itself is never scraped.
"""

from typing import ClassVar

from app.platforms.base import SearchBackedPlatform, interest_clause, location_clause
from app.schemas import Platform, QueryUnderstanding

_SITE_BY_TARGET = {
    "individual": "site:linkedin.com/in",
    "business": "site:linkedin.com/company",
}


class LinkedInPlatform(SearchBackedPlatform):
    name: ClassVar[Platform] = Platform.LINKEDIN

    def build_query(self, understanding: QueryUnderstanding) -> str:
        site = _SITE_BY_TARGET.get(
            understanding.target_type, "(site:linkedin.com/in OR site:linkedin.com/company)"
        )
        return f"{site} {interest_clause(understanding)} {location_clause(understanding)}"
