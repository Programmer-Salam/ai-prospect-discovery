"""Email: publicly published email addresses.

Pages that publish contact details for the target audience are discovered through Google
search; addresses are then extracted from the public text and validated. Addresses are
never generated or guessed (no "firstname@company.com" patterns).
"""

from typing import ClassVar

from app.platforms.base import SearchBackedPlatform, interest_clause, location_clause
from app.schemas import Platform, QueryUnderstanding


class EmailPlatform(SearchBackedPlatform):
    name: ClassVar[Platform] = Platform.EMAIL

    def build_query(self, understanding: QueryUnderstanding) -> str:
        return (
            f"{interest_clause(understanding)} {location_clause(understanding)} "
            '("email" OR "contact us" OR "@gmail.com")'
        )
