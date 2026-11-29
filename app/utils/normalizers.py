"""Deterministic helpers that turn raw URLs, titles and names into canonical forms.

Doing this without an LLM keeps it fast, free and predictable: a URL is only ever
accepted as a profile when it matches the platform's real profile URL format.
"""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from urllib.parse import parse_qs, urlsplit

from app.schemas import Platform


@dataclass(frozen=True, slots=True)
class ProfileRef:
    """A canonical public profile URL with its platform and handle (if the platform has one)."""

    platform: Platform
    url: str
    handle: str | None = None


# ----------------------------------------------------------------------------- hosts

SOCIAL_DOMAINS: dict[str, Platform] = {
    "instagram.com": Platform.INSTAGRAM,
    "facebook.com": Platform.FACEBOOK,
    "fb.com": Platform.FACEBOOK,
    "linkedin.com": Platform.LINKEDIN,
    "x.com": Platform.X,
    "twitter.com": Platform.X,
    "threads.net": Platform.THREADS,
    "threads.com": Platform.THREADS,
    "youtube.com": Platform.YOUTUBE,
}

# Pages on these sites are articles, listings or directories, never a prospect's own profile.
NON_PROFILE_DOMAINS: frozenset[str] = frozenset(
    {
        "wikipedia.org",
        "wikimedia.org",
        "wikidata.org",
        "yelp.com",
        "tripadvisor.com",
        "tripadvisor.in",
        "tripadvisor.co.uk",
        "tripadvisor.ae",
        "reddit.com",
        "quora.com",
        "pinterest.com",
        "tiktok.com",
        "eventbrite.com",
        "meetup.com",
        "google.com",
        "goo.gl",
        "bing.com",
        "amazon.com",
        "imdb.com",
        "glassdoor.com",
        "indeed.com",
        "crunchbase.com",
        "zoominfo.com",
        "rocketreach.co",
        "apollo.io",
        "nytimes.com",
        "washingtonpost.com",
        "bbc.co.uk",
        "bbc.com",
        "cnn.com",
        "forbes.com",
        "espn.com",
        "theguardian.com",
        "timesofindia.indiatimes.com",
        "gulfnews.com",
        "khaleejtimes.com",
        "medium.com",
        "youtu.be",
        "wa.me",
        "whatsapp.com",
        "t.me",
        "apple.com",
        "microsoft.com",
        "github.com",
        "zomato.com",
        "talabat.com",
        "deliveroo.ae",
        "ubereats.com",
        "opentable.com",
        "clutch.co",
        "upwork.com",
        "fiverr.com",
        "fandom.com",
        "britannica.com",
        "statista.com",
        "x.ai",
    }
)

# Hosts where several unrelated people/businesses share one domain (identity = first path part).
PATH_TENANT_HOSTS: frozenset[str] = frozenset({"linktr.ee", "about.me", "beacons.ai", "sites.google.com"})

_HOST_PREFIXES = ("www.", "m.", "mobile.", "web.", "business.")


def clean_host(host: str) -> str:
    host = host.lower().strip(".")
    for prefix in _HOST_PREFIXES:
        if host.startswith(prefix):
            host = host[len(prefix) :]
    return host


def domain_matches(host: str, domain: str) -> bool:
    """True when ``host`` is ``domain`` or one of its subdomains (e.g. uk.linkedin.com)."""
    return host == domain or host.endswith("." + domain)


def social_platform_for_host(host: str) -> Platform | None:
    host = clean_host(host)
    for domain, platform in SOCIAL_DOMAINS.items():
        if domain_matches(host, domain):
            return platform
    return None


def is_non_profile_domain(host: str) -> bool:
    host = clean_host(host)
    return any(domain_matches(host, domain) for domain in NON_PROFILE_DOMAINS)


# ------------------------------------------------------------------ profile parsing

_INSTAGRAM_USER = re.compile(r"^[A-Za-z0-9._]{1,30}$")
_INSTAGRAM_RESERVED = frozenset(
    {
        "p",
        "reel",
        "reels",
        "explore",
        "stories",
        "tv",
        "accounts",
        "about",
        "developer",
        "direct",
        "legal",
        "web",
        "tags",
        "locations",
        "s",
        "challenge",
        "privacy",
        "emails",
        "api",
        "popular",
    }
)
_X_USER = re.compile(r"^[A-Za-z0-9_]{1,15}$")
_X_RESERVED = frozenset(
    {
        "home",
        "explore",
        "search",
        "i",
        "hashtag",
        "intent",
        "share",
        "settings",
        "messages",
        "notifications",
        "login",
        "signup",
        "tos",
        "privacy",
        "compose",
        "account",
        "about",
        "download",
        "jobs",
        "logout",
        "who_to_follow",
        "following",
        "followers",
        "lists",
    }
)
_THREADS_USER = re.compile(r"^@([A-Za-z0-9._]{1,30})$")
_LINKEDIN_SLUG = re.compile(r"^[A-Za-z0-9\-_%.]{2,100}$")
_FACEBOOK_USER = re.compile(r"^[A-Za-z0-9.\-]{2,80}$")
_FACEBOOK_RESERVED = frozenset(
    {
        "groups",
        "events",
        "posts",
        "photo",
        "photos",
        "photo.php",
        "watch",
        "story.php",
        "permalink.php",
        "hashtag",
        "marketplace",
        "login",
        "login.php",
        "share",
        "sharer",
        "sharer.php",
        "help",
        "policies",
        "public",
        "search",
        "reel",
        "reels",
        "gaming",
        "live",
        "ads",
        "privacy",
        "l.php",
        "dialog",
        "plugins",
        "tr",
        "video.php",
        "videos",
        "notes",
        "media",
        "places",
        "fundraisers",
        "pg",
        "home.php",
        "recover",
        "settings",
        "bookmarks",
        "friends",
        "messages",
        "business",
        "legal",
        "about",
        "stories",
        "profile.php",
        "people",
        "pages",
    }
)
_YOUTUBE_HANDLE = re.compile(r"^@[A-Za-z0-9._\-]{3,30}$")
_YOUTUBE_CHANNEL_ID = re.compile(r"^UC[A-Za-z0-9_\-]{22}$")
_YOUTUBE_LEGACY = re.compile(r"^[A-Za-z0-9._\-]{1,100}$")


def _segments(path: str) -> list[str]:
    return [segment for segment in path.split("/") if segment]


def parse_social_profile(url: str) -> ProfileRef | None:
    """Return the canonical profile behind ``url``, or ``None`` if it is not a profile.

    Post URLs that contain the author's handle (e.g. ``x.com/<handle>/status/1``) resolve to
    the author's profile. Posts, hashtags, groups, search pages, etc. return ``None``.
    """
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None

    platform = social_platform_for_host(parts.hostname)
    segments = _segments(parts.path)
    if platform is None:
        return None

    if platform is Platform.INSTAGRAM:
        if segments and _INSTAGRAM_USER.match(segments[0]) and segments[0].lower() not in _INSTAGRAM_RESERVED:
            user = segments[0].lower()
            return ProfileRef(platform, f"https://www.instagram.com/{user}/", user)
        return None

    if platform is Platform.X:
        if segments and _X_USER.match(segments[0]) and segments[0].lower() not in _X_RESERVED:
            user = segments[0].lower()
            return ProfileRef(platform, f"https://x.com/{user}", user)
        return None

    if platform is Platform.THREADS:
        match = _THREADS_USER.match(segments[0]) if segments else None
        if match:
            user = match.group(1).lower()
            return ProfileRef(platform, f"https://www.threads.com/@{user}", user)
        return None

    if platform is Platform.LINKEDIN:
        if len(segments) >= 2 and segments[0] in ("in", "company") and _LINKEDIN_SLUG.match(segments[1]):
            slug = segments[1].lower()
            return ProfileRef(platform, f"https://www.linkedin.com/{segments[0]}/{slug}", slug)
        return None

    if platform is Platform.FACEBOOK:
        return _parse_facebook(parts.query, segments)

    if platform is Platform.YOUTUBE:
        return _parse_youtube(segments)

    return None


def _parse_facebook(query: str, segments: list[str]) -> ProfileRef | None:
    if segments[:1] == ["profile.php"]:
        profile_id = parse_qs(query).get("id", [""])[0]
        if profile_id.isdigit():
            return ProfileRef(
                Platform.FACEBOOK, f"https://www.facebook.com/profile.php?id={profile_id}", profile_id
            )
        return None
    if len(segments) >= 3 and segments[0] == "people" and segments[2].isdigit():
        return ProfileRef(
            Platform.FACEBOOK, f"https://www.facebook.com/people/{segments[1]}/{segments[2]}/", segments[2]
        )
    if segments and _FACEBOOK_USER.match(segments[0]) and segments[0].lower() not in _FACEBOOK_RESERVED:
        user = segments[0].lower()
        return ProfileRef(Platform.FACEBOOK, f"https://www.facebook.com/{user}", user)
    return None


def _parse_youtube(segments: list[str]) -> ProfileRef | None:
    if not segments:
        return None
    first = segments[0]
    if _YOUTUBE_HANDLE.match(first):
        handle = first.lower()
        return ProfileRef(Platform.YOUTUBE, f"https://www.youtube.com/{handle}", handle.lstrip("@"))
    if first == "channel" and len(segments) >= 2 and _YOUTUBE_CHANNEL_ID.match(segments[1]):
        return ProfileRef(Platform.YOUTUBE, f"https://www.youtube.com/channel/{segments[1]}", segments[1])
    if first in ("c", "user") and len(segments) >= 2 and _YOUTUBE_LEGACY.match(segments[1]):
        name = segments[1].lower()
        return ProfileRef(Platform.YOUTUBE, f"https://www.youtube.com/{first}/{name}", name)
    return None


def parse_website(url: str) -> ProfileRef | None:
    """Return a canonical website URL, or ``None`` for social, non-profile or invalid URLs."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    host = parts.hostname
    if parts.scheme not in ("http", "https") or not host or "." not in host:
        return None
    if social_platform_for_host(host) or is_non_profile_domain(host):
        return None
    path = parts.path.rstrip("/")
    return ProfileRef(Platform.WEBSITE, f"{parts.scheme}://{host.lower()}{path}", None)


def website_identity(url: str) -> str:
    """Key that identifies the owner of a website: its host, or host + first path part on shared hosts."""
    parts = urlsplit(url)
    host = clean_host(parts.hostname or "")
    if host in PATH_TENANT_HOSTS:
        segments = _segments(parts.path)
        return f"{host}/{segments[0].lower()}" if segments else host
    return host


# ---------------------------------------------------------------------- names & text

_TITLE_HANDLE = re.compile(r"\s*\(@[^)]*\)")
_TITLE_SEPARATORS = re.compile(r"\s+[|\-–—·•:/]\s+")
_PLATFORM_SUFFIX = re.compile(
    r"\s*(?:on\s+)?(?:instagram(?: photos and videos)?|facebook|linkedin|threads|youtube|twitter|x)\s*$",
    re.IGNORECASE,
)


def clean_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def name_from_title(title: str | None) -> str | None:
    """Extract a display name from a search-result title.

    ``"Jane Doe (@jdoe) • Instagram photos and videos"`` -> ``"Jane Doe"``
    ``"Jane Doe - Marketing Director - Acme | LinkedIn"`` -> ``"Jane Doe"``
    """
    text = clean_text(title)
    if not text:
        return None
    text = _TITLE_HANDLE.sub("", text)
    text = _TITLE_SEPARATORS.split(text)[0]
    text = _PLATFORM_SUFFIX.sub("", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("So", "Cs", "Co"))
    text = clean_text(text).strip(" -|•·,")
    if len(text) < 2 or not any(ch.isalpha() for ch in text):
        return None
    return text[:100]


def normalize_name(name: str) -> str:
    """Lower-case, accent-free, punctuation-free form used to compare names."""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_like = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return clean_text(re.sub(r"[^\w\s]", " ", ascii_like.casefold()))


def name_similarity(first: str, second: str) -> float:
    """0..1 similarity between two names, tolerant of extra words (e.g. a middle name)."""
    a, b = normalize_name(first), normalize_name(second)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    tokens_a, tokens_b = set(a.split()), set(b.split())
    shorter, longer = sorted((tokens_a, tokens_b), key=len)
    if len(shorter) >= 2 and shorter <= longer:
        return 0.9
    return SequenceMatcher(None, a, b).ratio()


def contains_term(text: str, term: str) -> bool:
    """Case-insensitive whole-word search (``"DC"`` matches ``"Washington, DC"``, not ``"DCX"``)."""
    term = clean_text(term)
    if not term:
        return False
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None
