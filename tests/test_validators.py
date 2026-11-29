import pytest

from app.utils.validators import (
    UnsafeURLError,
    ensure_public_url,
    extract_emails,
    extract_phones,
    extract_whatsapp_links,
    normalize_email,
    normalize_phone,
)


def test_extracts_and_normalises_valid_emails() -> None:
    text = "Contact: Info@JoesDiner.com or bookings@joesdiner.com. Logo: logo@2x.png"
    assert extract_emails(text) == ["info@joesdiner.com", "bookings@joesdiner.com"]


@pytest.mark.parametrize(
    "raw",
    ["jane@example.com", "noreply@acme.com", "security@facebook.com", "not-an-email", "a@b", "x@y.png"],
)
def test_rejects_placeholder_platform_and_invalid_emails(raw: str) -> None:
    assert normalize_email(raw) is None


def test_mailto_prefix_and_query_are_stripped() -> None:
    assert normalize_email("mailto:Jane@Acme.io?subject=hi") == "jane@acme.io"


def test_phone_numbers_are_validated_and_formatted() -> None:
    assert normalize_phone("+1 202-456-1111", None) == "+12024561111"
    assert normalize_phone("(202) 456-1111", "US") == "+12024561111"
    assert normalize_phone("12345", "US") is None


def test_extract_phones_ignores_non_phone_digits() -> None:
    text = "Founded 2019. Tickets $25. Call +1 202-456-1111 today."
    assert extract_phones(text, "US") == ["+12024561111"]


def test_whatsapp_links_are_extracted_not_invented() -> None:
    text = (
        "Chat: https://wa.me/12024561111 or api.whatsapp.com/send?phone=12024561111 "
        "group: https://chat.whatsapp.com/AbCdEf phone +1 202 456 1111"
    )
    assert extract_whatsapp_links(text) == ["https://wa.me/12024561111"]


def test_whatsapp_link_with_invalid_number_is_rejected() -> None:
    assert extract_whatsapp_links("https://wa.me/1234567") == []


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://[::1]/",
        "http://192.168.1.1/",
        "http://example.com:8080/",
        "file:///etc/passwd",
        "http://user:pass@example.com/",
    ],
)
async def test_ssrf_guard_blocks_internal_targets(url: str) -> None:
    with pytest.raises(UnsafeURLError):
        await ensure_public_url(url)


async def test_ssrf_guard_allows_public_ip_literal() -> None:
    await ensure_public_url("https://8.8.8.8/")


async def test_ssrf_guard_blocks_hostnames_resolving_to_private_ips(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    async def fake_getaddrinfo(*_args: object, **_kwargs: object) -> list[tuple]:
        return [(None, None, None, "", ("10.1.2.3", 443))]

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(UnsafeURLError, match="private"):
        await ensure_public_url("https://internal.example.org/")
