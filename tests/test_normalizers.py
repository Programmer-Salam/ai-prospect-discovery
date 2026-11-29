import pytest

from app.schemas import Platform
from app.utils.normalizers import (
    contains_term,
    name_from_title,
    name_similarity,
    parse_social_profile,
    parse_website,
    website_identity,
)


@pytest.mark.parametrize(
    ("url", "platform", "canonical", "handle"),
    [
        (
            "https://www.instagram.com/DCSoccerFan/",
            Platform.INSTAGRAM,
            "https://www.instagram.com/dcsoccerfan/",
            "dcsoccerfan",
        ),
        (
            "https://instagram.com/dcsoccerfan/reels/",
            Platform.INSTAGRAM,
            "https://www.instagram.com/dcsoccerfan/",
            "dcsoccerfan",
        ),
        ("https://twitter.com/JaneDoe/status/12345", Platform.X, "https://x.com/janedoe", "janedoe"),
        ("https://mobile.x.com/janedoe?lang=en", Platform.X, "https://x.com/janedoe", "janedoe"),
        (
            "https://www.threads.net/@jane.doe/post/abc",
            Platform.THREADS,
            "https://www.threads.com/@jane.doe",
            "jane.doe",
        ),
        (
            "https://uk.linkedin.com/in/jane-doe-123",
            Platform.LINKEDIN,
            "https://www.linkedin.com/in/jane-doe-123",
            "jane-doe-123",
        ),
        (
            "https://www.linkedin.com/company/acme-digital/about/",
            Platform.LINKEDIN,
            "https://www.linkedin.com/company/acme-digital",
            "acme-digital",
        ),
        (
            "https://m.facebook.com/JoesDiner/",
            Platform.FACEBOOK,
            "https://www.facebook.com/joesdiner",
            "joesdiner",
        ),
        (
            "https://www.facebook.com/profile.php?id=100012345",
            Platform.FACEBOOK,
            "https://www.facebook.com/profile.php?id=100012345",
            "100012345",
        ),
        (
            "https://www.youtube.com/@DCUnitedFans/videos",
            Platform.YOUTUBE,
            "https://www.youtube.com/@dcunitedfans",
            "dcunitedfans",
        ),
        (
            "https://www.youtube.com/channel/UC1234567890abcdefghijkl",
            Platform.YOUTUBE,
            "https://www.youtube.com/channel/UC1234567890abcdefghijkl",
            "UC1234567890abcdefghijkl",
        ),
    ],
)
def test_profile_urls_are_canonicalised(url: str, platform: Platform, canonical: str, handle: str) -> None:
    ref = parse_social_profile(url)
    assert ref is not None
    assert (ref.platform, ref.url, ref.handle) == (platform, canonical, handle)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.instagram.com/p/Cxyz123/",
        "https://www.instagram.com/explore/tags/football/",
        "https://x.com/hashtag/football",
        "https://x.com/search?q=football",
        "https://www.facebook.com/groups/dcfootball/",
        "https://www.facebook.com/events/123/",
        "https://www.linkedin.com/posts/jane_football-activity-1",
        "https://www.linkedin.com/pulse/some-article",
        "https://www.youtube.com/watch?v=abc",
        "https://www.threads.com/search?q=football",
        "ftp://instagram.com/jane",
    ],
)
def test_non_profile_social_urls_are_rejected(url: str) -> None:
    assert parse_social_profile(url) is None


def test_website_parsing() -> None:
    assert parse_website("https://Joes-Diner.com/contact/?utm=1#top").url == "https://joes-diner.com/contact"
    assert parse_website("https://en.wikipedia.org/wiki/Football") is None  # article site
    assert parse_website("https://www.instagram.com/jane/") is None  # social, handled separately
    assert parse_website("mailto:jane@example.com") is None


def test_website_identity_groups_pages_of_same_site() -> None:
    assert website_identity("https://www.joes.com/menu") == website_identity("https://joes.com/contact")
    assert website_identity("https://linktr.ee/jane") != website_identity("https://linktr.ee/john")


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Jane Doe (@janedoe) • Instagram photos and videos", "Jane Doe"),
        ("Jane Doe (@janedoe) / X", "Jane Doe"),
        ("Jane Doe - Marketing Director - Acme | LinkedIn", "Jane Doe"),
        ("Joe's Diner | Facebook", "Joe's Diner"),
        ("DC United Fans - YouTube", "DC United Fans"),
        ("⚽ Jane Doe ⚽", "Jane Doe"),
        ("", None),
        ("| - |", None),
    ],
)
def test_name_from_title(title: str, expected: str | None) -> None:
    assert name_from_title(title) == expected


def test_name_similarity() -> None:
    assert name_similarity("Jane Doe", "jane doe") == 1.0
    assert name_similarity("José Álvarez", "Jose Alvarez") == 1.0
    assert name_similarity("Jane Doe", "Jane Marie Doe") >= 0.9
    assert name_similarity("Jane Doe", "Michael Johnson") < 0.5


def test_contains_term_uses_word_boundaries() -> None:
    assert contains_term("Based in Washington, DC", "DC")
    assert not contains_term("DCX fan club", "DC")
    assert contains_term("I love SOCCER!", "soccer")
