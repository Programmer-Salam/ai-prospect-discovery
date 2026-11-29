"""WhatsApp: publicly published click-to-chat links (``wa.me/<number>``).

WhatsApp has no public directory or search API. Businesses and creators often publish a
wa.me link in their bio or on their website, so pages mentioning such links are discovered
through Google search and the links are extracted from the public text. Group invite links
are ignored, and a WhatsApp link is never derived from a plain phone number.
"""

from typing import ClassVar

from app.platforms.base import SearchBackedPlatform, interest_clause, location_clause
from app.schemas import Platform, QueryUnderstanding


class WhatsAppPlatform(SearchBackedPlatform):
    name: ClassVar[Platform] = Platform.WHATSAPP

    def build_query(self, understanding: QueryUnderstanding) -> str:
        return f'{interest_clause(understanding)} {location_clause(understanding)} ("wa.me" OR "whatsapp")'
