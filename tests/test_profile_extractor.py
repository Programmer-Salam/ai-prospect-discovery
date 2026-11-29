import httpx
import pytest
import respx

from app.config import Settings
from app.models import SearchHit
from app.schemas import Platform
from app.services import profile_extractor
from app.services.profile_extractor import SafePageFetcher, build_candidates, extract_page_details

SITE_HTML = """
<html><head><title>Joe's Diner | Dubai</title>
<meta name="description" content="Family restaurant in Dubai Marina.">
<script type="application/ld+json">{"@type": "Restaurant", "sameAs": ["https://www.instagram.com/joesdiner/"],
 "telephone": "+971 4 389 8888"}</script></head>
<body>
  <a href="mailto:hello@joesdiner.ae">Email us</a>
  <a href="https://wa.me/971501234567">WhatsApp</a>
  <a href="https://www.facebook.com/JoesDinerDubai">Facebook</a>
  <a href="https://www.instagram.com/p/abc123/">a post</a>
  <p>Questions? bookings@joesdiner.ae</p>
</body></html>
"""


def test_candidates_are_deduplicated_and_non_profiles_dropped() -> None:
    hits = [
        SearchHit(
            "https://www.instagram.com/janedoe/",
            "Jane Doe (@janedoe) • Instagram",
            "DC soccer fan",
            Platform.INSTAGRAM,
        ),
        SearchHit(
            "https://instagram.com/janedoe/reels/", "Jane Doe", "Email: jane.doe@gmail.com", Platform.WHATSAPP
        ),
        SearchHit("https://www.instagram.com/p/xyz/", "a post", "", Platform.INSTAGRAM),
        SearchHit("https://en.wikipedia.org/wiki/DC_United", "DC United", "", Platform.GOOGLE),
        SearchHit("https://joesdiner.ae/menu", "Menu", "", Platform.GOOGLE),
        SearchHit("https://www.joesdiner.ae/contact", "Contact", "Call +971 50 123 4567", Platform.EMAIL),
    ]
    candidates = build_candidates(hits, "AE")

    assert [c.profile.url for c in candidates] == [
        "https://www.instagram.com/janedoe/",
        "https://joesdiner.ae/menu",
    ]
    jane, diner = candidates
    assert jane.discovered_via == {Platform.INSTAGRAM, Platform.WHATSAPP}
    assert jane.emails == ["jane.doe@gmail.com"]
    assert "DC soccer fan" in jane.snippet
    assert diner.phones == ["+971501234567"]
    assert len(diner.sources) == 2


def test_page_details_extract_published_contacts_and_own_profiles() -> None:
    details = extract_page_details(SITE_HTML, "https://joesdiner.ae/", "AE")

    assert details.emails == ["hello@joesdiner.ae", "bookings@joesdiner.ae"]
    assert details.phones == ["+97143898888"]
    assert details.whatsapp == ["https://wa.me/971501234567"]
    assert {p.url for p in details.linked_profiles} == {
        "https://www.instagram.com/joesdiner/",
        "https://www.facebook.com/joesdinerdubai",
    }
    assert "Family restaurant in Dubai Marina" in details.text


def test_directory_pages_do_not_attach_other_peoples_profiles() -> None:
    html = "".join(f'<a href="https://www.instagram.com/user{i}/">u</a>' for i in range(5))
    details = extract_page_details(
        f"<html><body>{html}</body></html>", "https://directory.example.org/", None
    )
    assert details.linked_profiles == []


@pytest.fixture
def fetcher_settings() -> Settings:
    return Settings(_env_file=None)


async def test_fetcher_refuses_private_addresses(fetcher_settings: Settings) -> None:
    async with httpx.AsyncClient() as http:
        fetcher = SafePageFetcher(http, fetcher_settings)
        assert await fetcher.fetch_html("http://127.0.0.1/") is None


@respx.mock
async def test_fetcher_respects_robots_and_revalidates_redirects(
    fetcher_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[str] = []

    async def fake_guard(url: str) -> None:
        checked.append(url)

    monkeypatch.setattr(profile_extractor, "ensure_public_url", fake_guard)
    respx.get("https://site.example.com/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nDisallow: /private")
    )
    respx.get("https://site.example.com/").mock(
        return_value=httpx.Response(301, headers={"location": "/home"})
    )
    respx.get("https://site.example.com/home").mock(
        return_value=httpx.Response(200, html="<html><title>Home</title></html>")
    )

    async with httpx.AsyncClient() as http:
        fetcher = SafePageFetcher(http, fetcher_settings)
        page = await fetcher.fetch_html("https://site.example.com/")
        blocked = await fetcher.fetch_html("https://site.example.com/private/page")

    assert page == ("https://site.example.com/home", "<html><title>Home</title></html>")
    assert checked[:2] == ["https://site.example.com/", "https://site.example.com/home"]  # every hop checked
    assert blocked is None


@respx.mock
async def test_fetcher_ignores_non_html(fetcher_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_guard(url: str) -> None:
        return None

    monkeypatch.setattr(profile_extractor, "ensure_public_url", fake_guard)
    respx.get("https://files.example.com/robots.txt").mock(return_value=httpx.Response(404))
    respx.get("https://files.example.com/doc.pdf").mock(
        return_value=httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})
    )
    async with httpx.AsyncClient() as http:
        assert (
            await SafePageFetcher(http, fetcher_settings).fetch_html("https://files.example.com/doc.pdf")
            is None
        )
