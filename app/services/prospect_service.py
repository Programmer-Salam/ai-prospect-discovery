"""The discovery pipeline: understand -> discover -> extract -> enrich -> assess -> consolidate."""

import asyncio
import logging
import time

from app.errors import DiscoveryUnavailableError, SearchError
from app.models import Assessment, Candidate, SearchHit
from app.platforms.base import DiscoveryPlatform
from app.schemas import (
    DiscoveryMeta,
    LLMUsage,
    Platform,
    PlatformReport,
    Prospect,
    ProspectDiscoveryResponse,
    QueryUnderstanding,
    Relevance,
    SocialLink,
)
from app.services.deduplication_service import consolidate
from app.services.profile_extractor import WebsiteEnricher, build_candidates
from app.services.query_service import QueryService
from app.services.relevance_service import RelevanceService
from app.utils.cache import TTLCache

logger = logging.getLogger(__name__)

# Order of links inside a prospect (profiles first, then direct contact details).
LINK_ORDER = [
    Platform.FACEBOOK,
    Platform.INSTAGRAM,
    Platform.LINKEDIN,
    Platform.X,
    Platform.YOUTUBE,
    Platform.THREADS,
    Platform.WEBSITE,
    Platform.EMAIL,
    Platform.PHONE,
    Platform.WHATSAPP,
]
MAX_EVIDENCE = 3
MAX_SOURCES = 10


class ProspectService:
    def __init__(
        self,
        *,
        query_service: QueryService,
        platforms: list[DiscoveryPlatform],
        enricher: WebsiteEnricher,
        relevance: RelevanceService,
        platform_timeout: float,
        max_prospects: int,
        response_cache: TTLCache[ProspectDiscoveryResponse],
    ) -> None:
        self._query_service = query_service
        self._platforms = platforms
        self._enricher = enricher
        self._relevance = relevance
        self._platform_timeout = platform_timeout
        self._max_prospects = max_prospects
        self._cache = response_cache

    async def discover(self, query: str) -> ProspectDiscoveryResponse:
        started = time.perf_counter()
        cache_key = query.casefold()
        if (cached := self._cache.get(cache_key)) is not None:
            meta = cached.meta.model_copy(
                update={"cached": True, "duration_ms": int((time.perf_counter() - started) * 1000)}
            )
            return cached.model_copy(update={"query": query, "meta": meta})

        usage = LLMUsage()
        understanding = await self._query_service.understand(query, usage)

        hits, reports = await self._run_platforms(understanding)
        if not any(report.status == "ok" for report in reports):
            raise DiscoveryUnavailableError(
                "No discovery source is available: "
                + "; ".join(f"{r.platform}: {r.error}" for r in reports if r.error)
            )

        region = understanding.location.country_code
        candidates = build_candidates(hits, region)
        await self._enricher.enrich(candidates, region)
        assessments = await self._relevance.assess(candidates, understanding, usage)
        groups = consolidate(candidates, assessments)

        prospects = [self._build_prospect(group, assessments) for group in groups]
        prospects.sort(
            key=lambda p: (p.relevance.status == "confirmed", p.relevance.score, len(p.social_link)),
            reverse=True,
        )
        prospects = prospects[: self._max_prospects]

        response = ProspectDiscoveryResponse(
            success=True,
            query=query,
            total_prospects=len(prospects),
            prospects=prospects,
            understanding=understanding,
            platforms=reports,
            meta=DiscoveryMeta(
                duration_ms=int((time.perf_counter() - started) * 1000),
                candidates_found=len(candidates),
                llm=usage,
            ),
        )
        logger.info(
            "Query %r: %d hits, %d candidates, %d relevant, %d prospects in %d ms",
            query,
            len(hits),
            len(candidates),
            len(assessments),
            len(prospects),
            response.meta.duration_ms,
        )
        self._cache.set(cache_key, response)
        return response

    async def _run_platforms(
        self, understanding: QueryUnderstanding
    ) -> tuple[list[SearchHit], list[PlatformReport]]:
        """Run every platform concurrently; each one fails independently of the others."""
        results = await asyncio.gather(*(self._run_platform(p, understanding) for p in self._platforms))
        hits = [hit for platform_hits, _ in results for hit in platform_hits]
        return hits, [report for _, report in results]

    async def _run_platform(
        self, platform: DiscoveryPlatform, understanding: QueryUnderstanding
    ) -> tuple[list[SearchHit], PlatformReport]:
        name = platform.name.value
        if missing := platform.missing_settings():
            return [], PlatformReport(
                platform=name, status="skipped", error=f"Not configured: set {', '.join(missing)}"
            )
        try:
            hits = await asyncio.wait_for(platform.discover(understanding), timeout=self._platform_timeout)
        except SearchError as exc:
            error = str(exc)
        except TimeoutError:
            error = "The platform did not respond in time."
        except Exception:
            logger.exception("Unexpected error in platform %s", name)
            error = "Unexpected internal error."
        else:
            return hits, PlatformReport(platform=name, status="ok", results=len(hits))
        logger.warning("Platform %s failed: %s", name, error)
        return [], PlatformReport(platform=name, status="failed", error=error)

    @staticmethod
    def _build_prospect(group: list[Candidate], assessments: dict[str, Assessment]) -> Prospect:
        members = sorted(
            ((c, assessments[c.id]) for c in group),
            key=lambda pair: (pair[1].score, len(pair[1].name)),
            reverse=True,
        )
        best = members[0][1]

        links: list[SocialLink] = []
        seen: set[tuple[Platform, str]] = set()

        def add(platform: Platform, link: str) -> None:
            key = (platform, link.casefold())
            if key not in seen:
                seen.add(key)
                links.append(SocialLink(platform=platform, link=link))

        for candidate, _ in members:
            add(candidate.profile.platform, candidate.profile.url)
        for candidate, _ in members:
            for linked in candidate.linked_profiles:  # published by the prospect's own website
                add(linked.platform, linked.url)
            for email in candidate.emails:
                add(Platform.EMAIL, f"mailto:{email}")
            for phone in candidate.phones:
                add(Platform.PHONE, f"tel:{phone}")
            for whatsapp in candidate.whatsapp:
                add(Platform.WHATSAPP, whatsapp)
        links.sort(
            key=lambda link: (
                LINK_ORDER.index(link.platform) if link.platform in LINK_ORDER else len(LINK_ORDER)
            )
        )

        location_match = any(a.location_match for _, a in members)
        evidence: list[str] = []
        for _, assessment in members:
            evidence.extend(e for e in assessment.evidence if e not in evidence)
        sources: list[str] = []
        for candidate, _ in members:
            sources.extend(s for s in candidate.sources if s not in sources)

        bonus = 0.05 * (len(members) - 1)  # found independently on several platforms
        return Prospect(
            name=best.name,
            location=next((a.location for _, a in members if a.location), None),
            social_link=links,
            relevance=Relevance(
                score=round(min(best.score + bonus, 1.0), 2),
                status="confirmed" if location_match else "likely",
                interest_match=True,
                location_match=location_match,
                evidence=evidence[:MAX_EVIDENCE],
            ),
            sources=sources[:MAX_SOURCES],
        )
