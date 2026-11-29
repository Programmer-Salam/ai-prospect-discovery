import json

from app.errors import LLMError
from app.models import Assessment, Candidate
from app.schemas import LLMUsage, Platform
from app.services.deduplication_service import consolidate
from app.services.llm_service import LLMService
from app.services.relevance_service import RelevanceService
from tests.conftest import ScriptedLLM, football_dc, profile


def candidate(
    cid: str, platform: Platform, url: str, title: str, snippet: str, handle: str | None = None
) -> Candidate:
    return Candidate(id=cid, profile=profile(platform, url, handle), title=title, snippet=snippet)


def verdict(cid: str, **overrides: object) -> dict:
    base = {
        "id": cid,
        "is_profile": True,
        "profile_kind": "individual",
        "name": None,
        "location": None,
        "interest_match": "yes",
        "location_match": "yes",
        "evidence": None,
    }
    return {**base, **overrides}


def relevance_with(verdicts: list[dict]) -> RelevanceService:
    return RelevanceService(LLMService(ScriptedLLM(lambda *_: {"assessments": verdicts})), batch_size=25)


JANE = candidate(
    "c1",
    Platform.INSTAGRAM,
    "https://www.instagram.com/janedoe/",
    "Jane Doe (@janedoe) • Instagram",
    "Soccer mom and DC United fan. Washington DC",
    "janedoe",
)


async def test_grounded_llm_verdict_is_accepted() -> None:
    service = relevance_with(
        [verdict("c1", name="Jane Doe", evidence="DC United fan", location="Washington DC")]
    )
    result = await service.assess([JANE], football_dc(), LLMUsage())

    jane = result["c1"]
    assert jane.name == "Jane Doe"
    assert jane.location == "Washington DC"
    assert jane.location_match and jane.interest_match
    assert jane.evidence == ["DC United fan"]
    assert jane.score >= 0.9


async def test_hallucinated_name_location_and_evidence_are_discarded() -> None:
    service = relevance_with(
        [verdict("c1", name="Janet Smithson", location="Arlington VA", evidence="won the 2022 league title")]
    )
    jane = (await service.assess([JANE], football_dc(), LLMUsage()))["c1"]

    assert jane.name == "Jane Doe"  # falls back to the real profile title, never the invented name
    assert jane.evidence == []
    assert jane.location == "Washington DC, District of Columbia, USA"  # deterministic match in text


async def test_interest_claim_without_textual_support_is_rejected() -> None:
    unrelated = candidate(
        "c2", Platform.X, "https://x.com/bob", "Bob (@bob) / X", "Baker in Washington DC", "bob"
    )
    service = relevance_with([verdict("c2", interest_match="yes", evidence=None)])
    assert await service.assess([unrelated], football_dc(), LLMUsage()) == {}


async def test_non_profiles_and_contradicted_locations_are_dropped() -> None:
    article = candidate(
        "c3", Platform.WEBSITE, "https://news.site/top-10", "Top 10 football bars", "football in DC"
    )
    elsewhere = candidate(
        "c4", Platform.X, "https://x.com/leeds", "Leeds fan", "Football fan from Leeds, UK", "leeds"
    )
    service = relevance_with(
        [
            verdict("c3", is_profile=False),
            verdict("c4", location_match="no", evidence="Football fan from Leeds"),
        ]
    )
    assert await service.assess([article, elsewhere], football_dc(), LLMUsage()) == {}


async def test_rule_based_fallback_when_llm_fails() -> None:
    service = RelevanceService(LLMService(ScriptedLLM(lambda *_: LLMError("down"))), batch_size=25)
    result = await service.assess([JANE], football_dc(), LLMUsage())
    assert result["c1"].name == "Jane Doe"
    assert result["c1"].location_match is True


async def test_candidates_are_sent_in_batches() -> None:
    client = ScriptedLLM(
        lambda _s, prompt: {"assessments": [verdict(c["id"]) for c in json.loads(prompt)["candidates"]]}
    )
    service = RelevanceService(LLMService(client), batch_size=2)
    many = [
        candidate(
            f"c{i}", Platform.X, f"https://x.com/fan{i}", f"Fan {i}", "football fan Washington DC", f"fan{i}"
        )
        for i in range(5)
    ]
    result = await service.assess(many, football_dc(), LLMUsage())
    assert len(client.calls) == 3
    assert len(result) == 5


# --------------------------------------------------------------------------- dedup


def assessment(cid: str, name: str) -> Assessment:
    return Assessment(cid, name, "individual", None, True, True, [], 0.9)


def test_profiles_linked_by_the_owner_are_merged() -> None:
    site = candidate("w", Platform.WEBSITE, "https://joes.ae", "Joe's Diner", "")
    insta = candidate(
        "i", Platform.INSTAGRAM, "https://www.instagram.com/joesdiner/", "Joe's Diner", "", "joesdiner"
    )
    site.linked_profiles = [profile(Platform.INSTAGRAM, "https://www.instagram.com/joesdiner/")]
    groups = consolidate(
        [site, insta], {"w": assessment("w", "Joe's Diner"), "i": assessment("i", "Joes Diner")}
    )
    assert [[c.id for c in g] for g in groups] == [["w", "i"]]


def test_shared_email_merges_profiles() -> None:
    a = candidate("a", Platform.X, "https://x.com/jd", "Jane", "", "jd")
    b = candidate("b", Platform.FACEBOOK, "https://www.facebook.com/jane.d", "Jane D", "", "jane.d")
    a.emails = b.emails = ["jane@doe.dev"]
    groups = consolidate([a, b], {"a": assessment("a", "Jane"), "b": assessment("b", "Jane D")})
    assert len(groups) == 1


def test_same_handle_and_similar_name_merges() -> None:
    a = candidate("a", Platform.X, "https://x.com/dcsoccerjane", "", "", "dcsoccerjane")
    b = candidate("b", Platform.INSTAGRAM, "https://www.instagram.com/dcsoccerjane/", "", "", "dcsoccerjane")
    groups = consolidate([a, b], {"a": assessment("a", "Jane Doe"), "b": assessment("b", "Jane M. Doe")})
    assert len(groups) == 1


def test_same_handle_but_different_names_is_not_merged() -> None:
    a = candidate("a", Platform.X, "https://x.com/footballfan", "", "", "footballfan")
    b = candidate("b", Platform.INSTAGRAM, "https://www.instagram.com/footballfan/", "", "", "footballfan")
    groups = consolidate([a, b], {"a": assessment("a", "John Smith"), "b": assessment("b", "Maria Garcia")})
    assert len(groups) == 2


def test_same_name_alone_never_merges_different_people() -> None:
    a = candidate("a", Platform.LINKEDIN, "https://www.linkedin.com/in/john-smith-1", "", "", "john-smith-1")
    b = candidate("b", Platform.X, "https://x.com/jsmith_dc", "", "", "jsmith_dc")
    groups = consolidate([a, b], {"a": assessment("a", "John Smith"), "b": assessment("b", "John Smith")})
    assert len(groups) == 2


def test_irrelevant_candidates_are_excluded() -> None:
    a = candidate("a", Platform.X, "https://x.com/a", "", "", "a")
    assert consolidate([a], {}) == []


async def test_llm_cannot_reject_a_validated_social_profile_url() -> None:
    community = candidate(
        "c5",
        Platform.X,
        "https://x.com/dcsoccermoms",
        "DC Soccer Moms (@dcsoccermoms) / X",
        "Washington DC soccer fans community.",
        "dcsoccermoms",
    )
    service = relevance_with([verdict("c5", is_profile=False, name="DC Soccer Moms")])
    result = await service.assess([community], football_dc(), LLMUsage())
    assert result["c5"].name == "DC Soccer Moms"
