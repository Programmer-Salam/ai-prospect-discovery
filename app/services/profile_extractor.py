"""Profile extraction and public contact discovery.

1. ``build_candidates`` turns raw search hits into unique profiles: every URL is validated
   against the platform's real profile format, and contact details are extracted from the
   public snippet text.
2. ``WebsiteEnricher`` visits a limited number of candidate websites (SSRF-protected,
   robots.txt respected, size/time limited) to read publicly published contact details and the
   social profiles the website itself links to.
"""

import asyncio
import json
import logging
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from app.config import Settings
from app.models import Candidate, SearchHit
from app.schemas import Platform
from app.utils.normalizers import (
    ProfileRef,
    clean_text,
    parse_social_profile,
    parse_website,
    social_platform_for_host,
    website_identity,
)
from app.utils.validators import (
    UnsafeURLError,
    ensure_public_url,
    extract_emails,
    extract_phones,
    extract_whatsapp_links,
    is_fetchable_website,
    normalize_email,
    normalize_phone,
)

logger = logging.getLogger(__name__)

MAX_EMAILS = 3
MAX_PHONES = 2
MAX_WHATSAPP = 2
MAX_REDIRECTS = 3
PAGE_TEXT_CHARS = 600


def _identity_key(profile: ProfileRef) -> str:
    if profile.platform is Platform.WEBSITE:
        return f"website:{website_identity(profile.url)}"
    return f"{profile.platform.value}:{profile.url.casefold()}"


def build_candidates(hits: list[SearchHit], region: str | None) -> list[Candidate]:
    """Merge hits that point to the same profile into one candidate with all its public data."""
    by_key: dict[str, Candidate] = {}
    for hit in hits:
        profile = hit.profile or _resolve_profile(hit.url)
        if profile is None:
            continue
        key = _identity_key(profile)
        candidate = by_key.get(key)
        if candidate is None:
            candidate = Candidate(
                id=f"c{len(by_key) + 1}", profile=profile, title=hit.title, snippet=hit.snippet
            )
            by_key[key] = candidate
        elif hit.snippet and hit.snippet not in candidate.snippet:
            candidate.snippet = clean_text(f"{candidate.snippet} {hit.snippet}")[:1200]
        candidate.discovered_via.add(hit.discovered_via)
        candidate.country_code = candidate.country_code or hit.country_code
        if hit.url not in candidate.sources:
            candidate.sources.append(hit.url)

        public_text = f"{hit.title} {hit.snippet}"
        candidate.add_unique("emails", extract_emails(public_text), MAX_EMAILS)
        candidate.add_unique("phones", extract_phones(public_text, region), MAX_PHONES)
        candidate.add_unique("whatsapp", extract_whatsapp_links(public_text), MAX_WHATSAPP)
    return list(by_key.values())


def _resolve_profile(url: str) -> ProfileRef | None:
    host = urlsplit(url).hostname or ""
    if social_platform_for_host(host):
        return parse_social_profile(url)  # social URL: accept only real profile URLs
    return parse_website(url)


# --------------------------------------------------------------------------- enrichment


class SafePageFetcher:
    """Fetches public HTML pages without allowing SSRF, oversized downloads or robots violations."""

    def __init__(self, http: httpx.AsyncClient, settings: Settings) -> None:
        self._http = http
        self._timeout = settings.page_timeout_seconds
        self._max_bytes = settings.max_page_bytes
        self._user_agent = settings.user_agent
        self._robots: dict[str, RobotFileParser | None] = {}

    async def fetch_html(self, url: str) -> tuple[str, str] | None:
        """Return ``(final_url, html)`` or ``None`` if the page is unsafe, disallowed or not HTML."""
        for _ in range(MAX_REDIRECTS + 1):
            try:
                await ensure_public_url(url)
            except UnsafeURLError as exc:
                logger.info("Skipping unsafe URL %s: %s", url, exc)
                return None
            if not await self._allowed_by_robots(url):
                logger.info("robots.txt disallows %s", url)
                return None
            try:
                status, headers, body = await self._get(url)
            except httpx.HTTPError as exc:
                logger.info("Could not fetch %s (%s)", url, type(exc).__name__)
                return None
            if status in (301, 302, 303, 307, 308) and headers.get("location"):
                url = urljoin(url, headers["location"])  # re-validated on the next loop
                continue
            if status != 200 or "html" not in headers.get("content-type", ""):
                return None
            return url, body
        return None

    async def _get(self, url: str) -> tuple[int, httpx.Headers, str]:
        # Redirects are followed manually so every hop passes the SSRF check.
        request_headers = {"User-Agent": self._user_agent, "Accept": "text/html"}
        async with self._http.stream(
            "GET", url, headers=request_headers, timeout=self._timeout, follow_redirects=False
        ) as response:
            chunks: list[bytes] = []
            size = 0
            if response.status_code == 200:
                async for chunk in response.aiter_bytes():
                    chunks.append(chunk)
                    size += len(chunk)
                    if size >= self._max_bytes:
                        break
            encoding = response.encoding or "utf-8"
            return response.status_code, response.headers, b"".join(chunks).decode(encoding, errors="replace")

    async def _allowed_by_robots(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            self._robots[origin] = await self._load_robots(origin)
        parser = self._robots[origin]
        return parser is None or parser.can_fetch(self._user_agent, url)

    async def _load_robots(self, origin: str) -> RobotFileParser | None:
        """RFC 9309: a missing robots.txt (4xx) allows crawling; an unreachable one (5xx) does not."""
        parser = RobotFileParser()
        try:
            status, _, body = await self._get(f"{origin}/robots.txt")
        except httpx.HTTPError:
            return None
        if 400 <= status < 500:
            return None
        if status != 200:
            parser.disallow_all = True
            return parser
        parser.parse(body.splitlines())
        return parser


class WebsiteEnricher:
    def __init__(self, fetcher: SafePageFetcher, settings: Settings) -> None:
        self._fetcher = fetcher
        self._max_pages = settings.max_pages_to_fetch
        self._semaphore = asyncio.Semaphore(4)

    async def enrich(self, candidates: list[Candidate], region: str | None) -> None:
        websites = [
            c
            for c in candidates
            if c.profile.platform is Platform.WEBSITE and is_fetchable_website(c.profile.url)
        ][: self._max_pages]
        await asyncio.gather(*(self._enrich_one(candidate, region) for candidate in websites))

    async def _enrich_one(self, candidate: Candidate, region: str | None) -> None:
        async with self._semaphore:
            page = await self._fetcher.fetch_html(candidate.profile.url)
        if page is None:
            return
        final_url, html = page
        try:
            details = extract_page_details(html, final_url, region)
        except Exception:  # a malformed page must never break the request
            logger.exception("Could not parse %s", final_url)
            return
        candidate.page_text = details.text
        candidate.add_unique("emails", details.emails, MAX_EMAILS)
        candidate.add_unique("phones", details.phones, MAX_PHONES)
        candidate.add_unique("whatsapp", details.whatsapp, MAX_WHATSAPP)
        candidate.linked_profiles = details.linked_profiles
        if final_url not in candidate.sources:
            candidate.sources.append(final_url)


class PageDetails:
    def __init__(self) -> None:
        self.text = ""
        self.emails: list[str] = []
        self.phones: list[str] = []
        self.whatsapp: list[str] = []
        self.linked_profiles: list[ProfileRef] = []


def extract_page_details(html: str, base_url: str, region: str | None) -> PageDetails:
    """Read contact details and linked social profiles that a website publishes about itself."""
    soup = BeautifulSoup(html, "html.parser")
    details = PageDetails()
    social: dict[Platform, set[str]] = {}

    def add(values: list[str], target: list[str]) -> None:
        target.extend(value for value in values if value not in target)

    # Structured data (schema.org JSON-LD): sameAs links, email, telephone.
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        for node in data if isinstance(data, list) else [data]:
            if not isinstance(node, dict):
                continue
            same_as = node.get("sameAs") or []
            for link in same_as if isinstance(same_as, list) else [same_as]:
                if isinstance(link, str) and (ref := parse_social_profile(link)):
                    social.setdefault(ref.platform, set()).add(ref.url)
            if isinstance(node.get("email"), str) and (email := normalize_email(node["email"])):
                add([email], details.emails)
            if isinstance(node.get("telephone"), str) and (
                phone := normalize_phone(node["telephone"], region)
            ):
                add([phone], details.phones)

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        lowered = href.lower()
        if lowered.startswith("mailto:"):
            if email := normalize_email(href):
                add([email], details.emails)
        elif lowered.startswith("tel:"):
            if phone := normalize_phone(href[4:], region):
                add([phone], details.phones)
        elif "wa.me/" in lowered or "api.whatsapp.com/send" in lowered:
            add(extract_whatsapp_links(href), details.whatsapp)
        elif ref := parse_social_profile(urljoin(base_url, href)):
            social.setdefault(ref.platform, set()).add(ref.url)

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    title = clean_text(soup.title.get_text()) if soup.title else ""
    meta = soup.find("meta", attrs={"name": "description"})
    description = clean_text(str(meta.get("content", ""))) if meta else ""
    body_text = clean_text(soup.get_text(" "))
    body_emails = extract_emails(body_text)
    if len(body_emails) <= MAX_EMAILS:  # more than that = a directory listing other people's emails
        add(body_emails, details.emails)

    details.text = clean_text(f"{title} {description} {body_text}")[:PAGE_TEXT_CHARS]
    # One profile per platform = the site's own account. Many = a directory or listing page,
    # whose links belong to other people, so they are not attached to this candidate.
    details.linked_profiles = [
        ProfileRef(platform, next(iter(urls))) for platform, urls in social.items() if len(urls) == 1
    ]
    details.emails = details.emails[:MAX_EMAILS]
    details.phones = details.phones[:MAX_PHONES]
    details.whatsapp = details.whatsapp[:MAX_WHATSAPP]
    return details
