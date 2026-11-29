"""Internal data passed between pipeline steps (not part of the public API)."""

from dataclasses import dataclass, field

from app.schemas import Platform
from app.utils.normalizers import ProfileRef


@dataclass(slots=True)
class SearchHit:
    """One raw result returned by a discovery platform."""

    url: str
    title: str
    snippet: str
    discovered_via: Platform
    # Set when the platform's API already returns a canonical profile (e.g. YouTube Data API).
    profile: ProfileRef | None = None
    country_code: str | None = None


@dataclass(slots=True)
class Candidate:
    """A unique public profile or website that might be a prospect."""

    id: str
    profile: ProfileRef
    title: str
    snippet: str
    discovered_via: set[Platform] = field(default_factory=set)
    sources: list[str] = field(default_factory=list)
    page_text: str = ""
    country_code: str | None = None
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    whatsapp: list[str] = field(default_factory=list)
    # Profiles the candidate itself publishes (e.g. a website linking its Instagram page).
    linked_profiles: list[ProfileRef] = field(default_factory=list)

    @property
    def text(self) -> str:
        """All public text known about this candidate, used for relevance checks."""
        return " ".join(part for part in (self.title, self.snippet, self.page_text) if part)

    def add_unique(self, attribute: str, values: list[str], limit: int) -> None:
        current: list[str] = getattr(self, attribute)
        for value in values:
            if value not in current and len(current) < limit:
                current.append(value)


@dataclass(slots=True)
class Assessment:
    """Relevance verdict for one candidate, after grounding checks."""

    candidate_id: str
    name: str
    kind: str
    location: str | None
    interest_match: bool
    location_match: bool
    evidence: list[str]
    score: float
