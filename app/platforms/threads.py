"""Threads: public profiles (threads.net moved to threads.com in 2025; both are searched)."""

from typing import ClassVar

from app.platforms.base import SearchBackedPlatform, interest_clause, location_clause
from app.schemas import Platform, QueryUnderstanding


class ThreadsPlatform(SearchBackedPlatform):
    name: ClassVar[Platform] = Platform.THREADS

    def build_query(self, understanding: QueryUnderstanding) -> str:
        return (
            f"(site:threads.com OR site:threads.net) {interest_clause(understanding)} "
            f"{location_clause(understanding)}"
        )
