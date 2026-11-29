"""Application errors that map to clean HTTP error responses."""


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidQueryError(AppError):
    """The query is well-formed but is not a request to find people or businesses."""

    status_code = 422
    code = "invalid_query"


class RateLimitedError(AppError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class DiscoveryUnavailableError(AppError):
    """No discovery platform could run (missing credentials or every platform failed)."""

    status_code = 503
    code = "discovery_unavailable"


class LLMError(Exception):
    """The LLM call failed or returned an unusable response (handled internally with fallbacks)."""


class SearchError(Exception):
    """A search/platform API call failed (reported per platform, never fails the whole request)."""
