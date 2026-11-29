"""Application settings, loaded from environment variables or a local ``.env`` file.

Every credential is optional. A missing credential disables only the feature that needs
it (and the API reports this), it never crashes the application.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM -------------------------------------------------------------------------
    llm_provider: Literal["gemini", "anthropic"] = "gemini"

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Used automatically when the primary Gemini model is overloaded or unavailable.
    gemini_fallback_model: str | None = "gemini-3.1-flash-lite"
    # Optional Gemini 3+ thinking level (MINIMAL, LOW, MEDIUM, HIGH). Empty = model default.
    gemini_thinking_level: str | None = None

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high"] = "low"

    llm_timeout_seconds: float = Field(default=60.0, gt=0)

    # --- Discovery sources --------------------------------------------------------
    serper_api_key: SecretStr | None = None  # Google Search results (https://serper.dev)
    serpapi_api_key: SecretStr | None = None  # alternative Google Search API (https://serpapi.com)
    youtube_api_key: SecretStr | None = None  # YouTube Data API v3 (optional)

    results_per_query: int = Field(default=10, ge=1, le=20)
    search_concurrency: int = Field(default=4, ge=1, le=20)
    request_timeout_seconds: float = Field(default=20.0, gt=0)
    platform_timeout_seconds: float = Field(default=45.0, gt=0)

    # --- Website enrichment (public contact details on official websites) ----------
    max_pages_to_fetch: int = Field(default=8, ge=0, le=30)
    page_timeout_seconds: float = Field(default=8.0, gt=0)
    max_page_bytes: int = Field(default=1_000_000, ge=10_000)
    user_agent: str = "ProspectDiscoveryBot/1.0 (+https://github.com)"

    # --- Output, caching and protection ------------------------------------------
    max_prospects: int = Field(default=25, ge=1, le=100)
    llm_batch_size: int = Field(default=25, ge=1, le=60)
    cache_ttl_seconds: int = Field(default=3600, ge=0)
    cache_max_entries: int = Field(default=256, ge=1)
    rate_limit_per_minute: int = Field(default=10, ge=0)  # 0 disables rate limiting


@lru_cache
def get_settings() -> Settings:
    """Return one cached Settings instance (the .env file is read once)."""
    return Settings()
