"""FastAPI application entry point.

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 4000
"""

import utils.http_session
import utils.transport
import utils.session
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import get_settings
from app.errors import AppError, RateLimitedError
from app.platforms import build_platforms
from app.schemas import (
    ErrorBody,
    ErrorDetail,
    ErrorResponse,
    ProspectDiscoveryRequest,
    ProspectDiscoveryResponse,
)
from app.services.llm_service import LLMService, build_llm_client
from app.services.profile_extractor import SafePageFetcher, WebsiteEnricher
from app.services.prospect_service import ProspectService
from app.services.query_service import QueryService
from app.services.relevance_service import RelevanceService
from app.services.search_service import SearchService
from app.utils.cache import TTLCache
from app.utils.rate_limit import SlidingWindowRateLimiter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
# HTTP client libraries log full request URLs at INFO level; keep them quiet so no query
# parameters (some APIs only accept keys as parameters) ever end up in logs.
for _noisy_logger in ("httpx", "httpx2"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create shared clients and services once at startup; close them on shutdown."""
    settings = get_settings()
    async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as http:

        def cache() -> TTLCache[Any]:
            return TTLCache(settings.cache_ttl_seconds, settings.cache_max_entries)

        llm = LLMService(build_llm_client(settings, http))
        search = (
            SearchService(http, settings, cache())
            if settings.serper_api_key or settings.serpapi_api_key
            else None
        )
        platforms = build_platforms(http, settings, search)

        app.state.settings = settings
        app.state.llm = llm
        app.state.platforms = platforms
        app.state.rate_limiter = SlidingWindowRateLimiter(settings.rate_limit_per_minute)
        app.state.prospect_service = ProspectService(
            query_service=QueryService(llm, cache()),
            platforms=platforms,
            enricher=WebsiteEnricher(SafePageFetcher(http, settings), settings),
            relevance=RelevanceService(llm, settings.llm_batch_size),
            platform_timeout=settings.platform_timeout_seconds,
            max_prospects=settings.max_prospects,
            response_cache=cache(),
        )
        logger.info("LLM: %s | search: %s", llm.description, search.provider if search else "not configured")
        yield


app = FastAPI(
    title="AI-Powered Multi-Platform Prospect Discovery API",
    description=(
        "Discovers relevant public prospects across Google, LinkedIn, X, YouTube, Instagram, WhatsApp, "
        "Facebook, Email and Threads from a natural-language query, consolidates duplicate profiles and "
        "returns validated public contact information."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------------------ errors


def _error(
    status_code: int, code: str, message: str, details: list[ErrorDetail] | None = None, **headers: str
) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, details=details or []))
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers or None)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    details = []
    for error in exc.errors():
        if error["type"] == "json_invalid":
            details.append(ErrorDetail(field="body", message="Request body is not valid JSON."))
            continue
        field = ".".join(str(part) for part in error["loc"] if part != "body") or "body"
        details.append(ErrorDetail(field=field, message=str(error["msg"]).removeprefix("Value error, ")))
    return _error(
        status.HTTP_422_UNPROCESSABLE_CONTENT, "validation_error", "The request is invalid.", details
    )


@app.exception_handler(AppError)
async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    headers = {"Retry-After": str(int(exc.retry_after))} if isinstance(exc, RateLimitedError) else {}
    return _error(exc.status_code, exc.code, exc.message, **headers)


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    return _error(exc.status_code, "http_error", str(exc.detail))


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error", exc_info=exc)
    return _error(
        500, "internal_error", "An unexpected error occurred."
    )  # internal details are never exposed


# -------------------------------------------------------------------------- dependencies


def get_prospect_service(request: Request) -> ProspectService:
    return request.app.state.prospect_service


def enforce_rate_limit(request: Request) -> None:
    client_id = request.client.host if request.client else "unknown"
    if (retry_after := request.app.state.rate_limiter.check(client_id)) is not None:
        raise RateLimitedError("Too many requests. Please retry later.", retry_after)


# -------------------------------------------------------------------------------- routes


@app.get("/", tags=["System"], summary="Service information")
async def root() -> dict[str, str]:
    return {
        "service": app.title,
        "endpoint": "POST /prospect-discovery",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["System"], summary="Health and configuration status")
async def health(request: Request) -> dict[str, Any]:
    """Shows which integrations are configured (never the credentials themselves)."""
    platforms = request.app.state.platforms
    return {
        "status": "ok",
        "llm": request.app.state.llm.description,
        "platforms": {
            p.name.value: "ready" if not p.missing_settings() else "not configured" for p in platforms
        },
    }


@app.post(
    "/prospect-discovery",
    tags=["Prospect Discovery"],
    summary="Discover public prospects from a natural-language query",
    responses={
        422: {"model": ErrorResponse, "description": "Invalid input or not a prospect query"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        503: {"model": ErrorResponse, "description": "No discovery source available"},
    },
    dependencies=[Depends(enforce_rate_limit)],
)
async def prospect_discovery(
    payload: ProspectDiscoveryRequest,
    service: Annotated[ProspectService, Depends(get_prospect_service)],
) -> ProspectDiscoveryResponse:
    """Understand the query, search every supported platform concurrently, validate profiles and
    contact details, keep relevant prospects only and merge profiles that belong to the same prospect."""
    return await service.discover(payload.query)
