"""Run the full pipeline with a REAL LLM and RECORDED search results.

Useful to verify query understanding, relevance classification, grounding and
consolidation end to end without spending search-API credits. Only the Google search
API (Serper format) is replaced by the recorded results below; every LLM call is real.

Usage (needs GEMINI_API_KEY or ANTHROPIC_API_KEY in .env):
    python scripts/demo_recorded_search.py
Output: docs/samples/demo-recorded-search.json
"""

import json
import os
import re
import sys
from pathlib import Path

import httpx
import respx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # make the `app` package importable when run as a script

QUERY = "Football lovers in Washington DC in USA"
OUTPUT = ROOT / "docs" / "samples" / "demo-recorded-search.json"

RECORDED_RESULTS = {
    "instagram.com": [
        {
            "title": "DC Soccer Moms (@dcsoccermoms) • Instagram photos and videos",
            "link": "https://www.instagram.com/dcsoccermoms/",
            "snippet": (
                "Soccer-obsessed moms in Washington DC ⚽ Watch parties at Audi Field. hello@dcsoccermoms.com"
            ),
        },
        {"title": "Instagram post", "link": "https://www.instagram.com/p/C1abc/", "snippet": "great game"},
    ],
    "x.com": [
        {
            "title": "DC Soccer Moms (@dcsoccermoms) / X",
            "link": "https://x.com/dcsoccermoms/status/123",
            "snippet": "Washington DC soccer fans community. Matchday every Saturday.",
        },
        {
            "title": "Bob Baker (@bobbakes) / X",
            "link": "https://x.com/bobbakes",
            "snippet": "Sourdough baker in Washington DC.",
        },
    ],
    "linkedin.com": [
        {
            "title": "Marcus Lee - Youth Football Coach - DC Stoddert Soccer | LinkedIn",
            "link": "https://www.linkedin.com/in/marcus-lee-dc",
            "snippet": "Washington, District of Columbia · Youth soccer coach and lifelong football fan.",
        },
        {
            "title": "Top 10 football bars in DC | LinkedIn",
            "link": "https://www.linkedin.com/pulse/top-10-football-bars-dc",
            "snippet": "A list of places to watch games.",
        },
    ],
}


def recorded_search(request: httpx.Request) -> httpx.Response:
    query = json.loads(request.content)["q"]
    for site, results in RECORDED_RESULTS.items():
        if re.search(rf"(?<!-)site:{re.escape(site)}", query):  # "-site:x.com" is an exclusion
            return httpx.Response(200, json={"organic": results})
    return httpx.Response(200, json={"organic": []})


def main() -> None:
    os.environ["SERPER_API_KEY"] = "recorded"  # routed to the recorded results below
    os.environ["SERPAPI_API_KEY"] = ""
    os.environ["MAX_PAGES_TO_FETCH"] = "0"

    from app.config import get_settings
    from app.main import app

    get_settings.cache_clear()
    with respx.mock(assert_all_called=False) as mock:
        mock.post("https://google.serper.dev/search").mock(side_effect=recorded_search)
        mock.route(host="generativelanguage.googleapis.com").pass_through()
        mock.route(host="api.anthropic.com").pass_through()
        with TestClient(app) as client:
            response = client.post("/prospect-discovery", json={"query": QUERY})
    body = response.json()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"HTTP {response.status_code}: {body.get('total_prospects')} prospects -> {OUTPUT}")
    print(json.dumps(body.get("meta"), indent=2))


if __name__ == "__main__":
    main()
