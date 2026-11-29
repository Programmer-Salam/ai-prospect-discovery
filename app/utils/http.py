"""HTTP helper with retries, exponential backoff and ``Retry-After`` support."""

import asyncio
import logging
import random
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 10.0


def _retry_delay(attempt: int, response: httpx.Response | None, base_delay: float) -> float:
    if response is not None:
        retry_after = response.headers.get("retry-after", "")
        if retry_after.replace(".", "", 1).isdigit():
            return min(float(retry_after), MAX_RETRY_AFTER_SECONDS)
    return base_delay * (2**attempt) + random.uniform(0, base_delay)  # noqa: S311 (jitter, not security)


async def request_with_retries(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    retries: int = 2,
    base_delay: float = 0.5,
    **kwargs: Any,
) -> httpx.Response:
    """Send a request, retrying rate limits (429), server errors (5xx) and network errors.

    Client errors such as 400/401/403 are not retried: repeating them cannot succeed.
    Raises ``httpx.HTTPStatusError`` for a final non-2xx response.
    """
    for attempt in range(retries + 1):
        response: httpx.Response | None = None
        try:
            response = await client.request(method, url, **kwargs)
        except httpx.TransportError:
            if attempt == retries:
                raise
        else:
            if response.status_code not in RETRYABLE_STATUS or attempt == retries:
                response.raise_for_status()
                return response
        delay = _retry_delay(attempt, response, base_delay)
        logger.info("Retrying %s %s in %.1fs (attempt %d)", method, url.split("?")[0], delay, attempt + 2)
        await asyncio.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
