"""Validation of public contact details and of URLs the server is allowed to fetch.

Contact details are only ever *extracted* from public text and then validated. Nothing
here generates or guesses an email address or phone number.
"""

import asyncio
import ipaddress
import re
import socket
from urllib.parse import urlsplit

import phonenumbers
from email_validator import EmailNotValidError, validate_email

from app.utils.normalizers import clean_host, is_non_profile_domain, social_platform_for_host

# ---------------------------------------------------------------------------- emails

_EMAIL_CANDIDATE = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}(?![\w-])")
_NOT_A_TLD = frozenset({"png", "jpg", "jpeg", "gif", "webp", "svg", "css", "js", "ico", "bmp", "avif"})
_PLACEHOLDER_DOMAINS = frozenset(
    {
        "example.com",
        "example.org",
        "example.net",
        "domain.com",
        "email.com",
        "yourdomain.com",
        "sentry.io",
        "wixpress.com",
        "sentry-next.wixpress.com",
        "test.com",
        "company.com",
    }
)
_PLACEHOLDER_LOCAL_PARTS = frozenset({"name", "email", "your.email", "yourname", "user", "username", "test"})


def normalize_email(raw: str) -> str | None:
    """Return the normalized email if it is syntactically valid and not a placeholder."""
    candidate = raw.strip().strip(".").removeprefix("mailto:").split("?")[0]
    try:
        result = validate_email(candidate, check_deliverability=False)
    except EmailNotValidError:
        return None
    email = result.normalized.lower()
    local, _, domain = email.partition("@")
    if domain.rsplit(".", 1)[-1] in _NOT_A_TLD or domain in _PLACEHOLDER_DOMAINS:
        return None
    if local in _PLACEHOLDER_LOCAL_PARTS or local.startswith("noreply") or local.startswith("no-reply"):
        return None
    if social_platform_for_host(domain):  # e.g. security@facebook.com is not the prospect's email
        return None
    return email


def extract_emails(text: str) -> list[str]:
    found: list[str] = []
    for match in _EMAIL_CANDIDATE.findall(text or ""):
        email = normalize_email(match)
        if email and email not in found:
            found.append(email)
    return found


# ---------------------------------------------------------------------------- phones


def normalize_phone(raw: str, region: str | None) -> str | None:
    """Return the E.164 form (``+12025550123``) of a valid phone number, else ``None``."""
    try:
        number = phonenumbers.parse(raw, region if region else None)
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_valid_number(number):
        return None
    return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)


def extract_phones(text: str, region: str | None) -> list[str]:
    """Find valid phone numbers in free text.

    ``region`` (ISO alpha-2) lets numbers written in national format be recognised. The
    VALID leniency ignores dates, prices and other digit sequences that are not real numbers.
    """
    found: list[str] = []
    matcher = phonenumbers.PhoneNumberMatcher(
        text or "", region or None, leniency=phonenumbers.Leniency.VALID
    )
    for match in matcher:
        e164 = phonenumbers.format_number(match.number, phonenumbers.PhoneNumberFormat.E164)
        if e164 not in found:
            found.append(e164)
    return found


# -------------------------------------------------------------------------- WhatsApp

_WHATSAPP_LINK = re.compile(
    r"(?:https?://)?(?:www\.)?(?:wa\.me/|api\.whatsapp\.com/send/?\?(?:[^\s\"'<>]*&)?phone=)\+?(\d{7,15})",
    re.IGNORECASE,
)


def extract_whatsapp_links(text: str) -> list[str]:
    """Find published WhatsApp click-to-chat links and return them as ``https://wa.me/<number>``.

    Group invite links (chat.whatsapp.com) are deliberately ignored: they are not a person's
    contact. A WhatsApp link is never derived from a plain phone number (that would be a guess).
    """
    found: list[str] = []
    for digits in _WHATSAPP_LINK.findall(text or ""):
        if normalize_phone(f"+{digits}", None):
            link = f"https://wa.me/{digits}"
            if link not in found:
                found.append(link)
    return found


# ------------------------------------------------------------------- SSRF protection


class UnsafeURLError(ValueError):
    """The URL points to a private/internal address or uses a forbidden scheme or port."""


_ALLOWED_PORTS = {None, 80, 443}


def _is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


async def ensure_public_url(url: str) -> None:
    """Raise ``UnsafeURLError`` unless ``url`` is http(s) on a standard port and every IP its
    host resolves to is a public internet address.

    This blocks server-side request forgery (SSRF): search results are untrusted input, so the
    server must never be tricked into requesting localhost, cloud metadata endpoints
    (169.254.169.254) or private network addresses.
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UnsafeURLError("Malformed URL.") from exc
    host = parts.hostname
    if parts.scheme not in ("http", "https") or not host:
        raise UnsafeURLError("Only http(s) URLs with a host are allowed.")
    if port not in _ALLOWED_PORTS:
        raise UnsafeURLError("Only the standard ports 80 and 443 are allowed.")
    if parts.username or parts.password:
        raise UnsafeURLError("URLs with credentials are not allowed.")

    try:
        literal_ip_is_public = _is_public_ip(host)
    except ValueError:
        literal_ip_is_public = None  # not an IP literal: resolve the hostname below
    if literal_ip_is_public is not None:
        if not literal_ip_is_public:
            raise UnsafeURLError("Private or reserved IP addresses are not allowed.")
        return

    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError("Host name could not be resolved.") from exc
    addresses = {info[4][0] for info in infos}
    if not addresses or not all(_is_public_ip(address) for address in addresses):
        raise UnsafeURLError("Host resolves to a private or reserved address.")


def is_fetchable_website(url: str) -> bool:
    """Cheap pre-check before the (async) DNS-based SSRF check."""
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return False
    host = clean_host(host)
    return bool(host) and not social_platform_for_host(host) and not is_non_profile_domain(host)
