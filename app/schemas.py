"""Public API contract: request, response and error models.

Pydantic validates incoming requests before any code runs, and every response is built
from these models, so the API can only ever return the documented JSON structure.
"""

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 300
_HAS_WORD = re.compile(r"[^\W\d_]{2,}")  # at least one word of 2+ letters (any alphabet)
_URL_ONLY = re.compile(r"^\s*(https?://|www\.)\S+\s*$", re.IGNORECASE)


class Platform(StrEnum):
    """Platform names used in ``social_link`` (the names defined in the assessment).

    ``Website`` and ``Phone`` are added because the brief requires phone numbers in
    ``social_link`` and states that Google results must be returned as the actual
    profile/website, not as a generic search-result URL.
    """

    GOOGLE = "Google"
    LINKEDIN = "LinkedIn"
    X = "X"
    YOUTUBE = "YouTube"
    INSTAGRAM = "Instagram"
    WHATSAPP = "WhatsApp"
    FACEBOOK = "Facebook"
    EMAIL = "Email"
    THREADS = "Threads"
    WEBSITE = "Website"
    PHONE = "Phone"


# --------------------------------------------------------------------------- request


class ProspectDiscoveryRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={"examples": [{"query": "Football lovers in Washington DC in USA"}]},
    )

    query: str = Field(
        min_length=MIN_QUERY_LENGTH,
        max_length=MAX_QUERY_LENGTH,
        description="Natural-language description of the prospects to find, including a location.",
    )

    @field_validator("query")
    @classmethod
    def must_be_natural_language(cls, value: str) -> str:
        value = re.sub(r"\s+", " ", value)
        if _URL_ONLY.match(value):
            raise ValueError("Query must describe an audience, not be a URL.")
        if not _HAS_WORD.search(value):
            raise ValueError("Query must contain words describing an audience and a location.")
        return value


# --------------------------------------------------------------------- understanding


class Location(BaseModel):
    city: str | None = None
    state: str | None = None
    country: str | None = None
    country_code: str | None = Field(default=None, description="ISO 3166-1 alpha-2 code, e.g. US.")

    def search_terms(self) -> list[str]:
        """Most specific location names first, without duplicates."""
        terms: list[str] = []
        for part in (self.city, self.state, self.country):
            if part and part.casefold() not in {t.casefold() for t in terms}:
                terms.append(part)
        return terms

    def label(self) -> str | None:
        return ", ".join(self.search_terms()) or None


class QueryUnderstanding(BaseModel):
    """Structured search parameters extracted from the natural-language query."""

    interest: str
    audience: str
    location: Location
    target_type: Literal["individual", "business", "any"] = "any"
    keywords: list[str] = Field(default_factory=list, description="Search phrases and synonyms.")
    source: Literal["llm", "heuristic"] = Field(
        default="llm", description="Whether the query was understood by the LLM or the rule-based fallback."
    )


# --------------------------------------------------------------------------- response


class SocialLink(BaseModel):
    platform: Platform
    link: str


class Relevance(BaseModel):
    """Why this prospect matches the query. Only evidence quoted from public sources is shown."""

    score: float = Field(ge=0, le=1)
    status: Literal["confirmed", "likely"] = Field(
        description="confirmed = interest AND location are supported by public evidence; "
        "likely = interest is supported, location not explicitly stated."
    )
    interest_match: bool
    location_match: bool
    evidence: list[str] = Field(default_factory=list, description="Verbatim snippets from public sources.")


class Prospect(BaseModel):
    name: str
    location: str | None = None
    social_link: list[SocialLink]
    relevance: Relevance
    sources: list[str] = Field(default_factory=list, description="Public URLs the information came from.")


class PlatformReport(BaseModel):
    platform: str
    status: Literal["ok", "failed", "skipped"]
    results: int = 0
    error: str | None = None


class LLMUsage(BaseModel):
    provider: str | None = None
    model: str | None = None
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class DiscoveryMeta(BaseModel):
    duration_ms: int
    cached: bool = False
    candidates_found: int = 0
    llm: LLMUsage = Field(default_factory=LLMUsage)


class ProspectDiscoveryResponse(BaseModel):
    success: bool
    query: str
    total_prospects: int
    prospects: list[Prospect]
    understanding: QueryUnderstanding
    platforms: list[PlatformReport]
    meta: DiscoveryMeta


# ----------------------------------------------------------------------------- errors


class ErrorDetail(BaseModel):
    field: str | None = None
    message: str


class ErrorBody(BaseModel):
    code: str = Field(examples=["validation_error"])
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    error: ErrorBody
