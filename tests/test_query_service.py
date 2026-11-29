import pytest

from app.errors import InvalidQueryError, LLMError
from app.schemas import LLMUsage
from app.services.llm_service import LLMService
from app.services.query_service import QueryService, heuristic_understanding
from app.utils.cache import TTLCache
from tests.conftest import ScriptedLLM

LLM_ANSWER = {
    "is_prospect_query": True,
    "rejection_reason": None,
    "interest": "Football",
    "audience": "Football lovers",
    "target_type": "individual",
    "keywords": ["football", "soccer", "#football", "Football"],
    "city": "Washington DC",
    "state": "District of Columbia",
    "country": "USA",
    "country_code": "us",
}


def make_service(responder: object) -> tuple[QueryService, ScriptedLLM]:
    client = ScriptedLLM(responder)
    return QueryService(LLMService(client), TTLCache(3600, 10)), client


async def test_llm_understanding_is_validated_and_normalised() -> None:
    service, _ = make_service(lambda *_: LLM_ANSWER)
    usage = LLMUsage()

    result = await service.understand("Football lovers in Washington DC in USA", usage)

    assert result.source == "llm"
    assert result.interest == "Football"
    assert result.location.city == "Washington DC"
    assert result.location.state == "District of Columbia"
    assert result.location.country_code == "US"  # upper-cased
    assert result.keywords == ["football", "soccer"]  # '#' removed, duplicates removed
    assert usage.calls == 1 and usage.input_tokens == 100


async def test_understanding_is_cached() -> None:
    service, client = make_service(lambda *_: LLM_ANSWER)
    await service.understand("Football lovers in Washington DC in USA", LLMUsage())
    await service.understand("football lovers in washington dc in usa", LLMUsage())
    assert len(client.calls) == 1


async def test_non_prospect_query_is_rejected() -> None:
    answer = {**LLM_ANSWER, "is_prospect_query": False, "rejection_reason": "This is a maths question."}
    service, _ = make_service(lambda *_: answer)
    with pytest.raises(InvalidQueryError, match="maths"):
        await service.understand("What is 2 plus 2", LLMUsage())


async def test_llm_failure_falls_back_to_rules() -> None:
    service, _ = make_service(lambda *_: LLMError("down"))
    result = await service.understand("Cricket lovers in Ahmedabad India", LLMUsage())
    assert result.source == "heuristic"
    assert result.location.city == "Ahmedabad"
    assert result.location.country_code == "IN"


async def test_invalid_llm_json_is_retried_once_then_falls_back() -> None:
    service, client = make_service(lambda *_: "not json")
    result = await service.understand("Startup founders in London UK", LLMUsage())
    assert len(client.calls) == 2
    assert result.source == "heuristic"


@pytest.mark.parametrize(
    ("query", "interest", "city", "country", "code", "target"),
    [
        ("Football lovers in Washington DC in USA", "Football", "Washington DC", "USA", "US", "individual"),
        (
            "Digital marketing agency owners in New York USA",
            "Digital marketing agency",
            "New York",
            "USA",
            "US",
            "any",
        ),
        ("Startup founders in London UK", "Startup", "London", "UK", "GB", "any"),
        ("Cricket lovers in Ahmedabad India", "Cricket", "Ahmedabad", "India", "IN", "individual"),
        ("Restaurant owners in Dubai UAE", "Restaurant", "Dubai", "UAE", "AE", "any"),
    ],
)
def test_rule_based_parser_handles_assessment_test_queries(
    query: str, interest: str, city: str, country: str, code: str, target: str
) -> None:
    result = heuristic_understanding(query)
    assert result.interest == interest
    assert result.location.city == city
    assert result.location.country == country
    assert result.location.country_code == code
    assert result.target_type == target
