"""Per-client rate limiting for the public endpoint.

Every discovery request spends paid search and LLM credits, so a deployed instance must
not let one client exhaust them.
"""

import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    MAX_TRACKED_CLIENTS = 10_000

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self._max_requests = max_requests
        self._window = window_seconds
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)

    def check(self, client_id: str) -> float | None:
        """Record a request. Return ``None`` if allowed, else the seconds until a retry is allowed."""
        if self._max_requests <= 0:
            return None
        now = time.monotonic()
        hits = self._hits[client_id]
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._max_requests:
            return max(self._window - (now - hits[0]), 1.0)
        hits.append(now)
        if len(self._hits) > self.MAX_TRACKED_CLIENTS:
            self._forget_idle_clients(now)
        return None

    def _forget_idle_clients(self, now: float) -> None:
        idle = [key for key, times in self._hits.items() if not times or now - times[-1] >= self._window]
        for key in idle:
            del self._hits[key]
