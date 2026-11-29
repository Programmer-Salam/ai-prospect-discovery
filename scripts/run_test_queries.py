"""Run the assessment's practical test queries against a running server and save the results.

Usage (server must be running):
    python scripts/run_test_queries.py                      # http://localhost:4000
    python scripts/run_test_queries.py https://your-app.onrender.com

Each response is saved to docs/samples/<n>-<slug>.json and a summary is printed.
"""

import json
import re
import sys
import time
from pathlib import Path

import httpx

TEST_QUERIES = [
    "Football lovers in Washington DC in USA",
    "Digital marketing agency owners in New York USA",
    "Startup founders in London UK",
    "Cricket lovers in Ahmedabad India",
    "Restaurant owners in Dubai UAE",
]
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "samples"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def main() -> None:
    base_url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:4000").rstrip("/")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=180) as client:
        for number, query in enumerate(TEST_QUERIES, start=1):
            started = time.perf_counter()
            response = client.post(f"{base_url}/prospect-discovery", json={"query": query})
            elapsed = time.perf_counter() - started
            body = response.json()
            path = OUTPUT_DIR / f"{number}-{slug(query)}.json"
            path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            if response.status_code != 200:
                print(f"[{number}] {query!r}: HTTP {response.status_code} {body.get('error')}")
                continue
            llm = body["meta"]["llm"]
            ok = sum(1 for p in body["platforms"] if p["status"] == "ok")
            platforms = f"{ok}/{len(body['platforms'])}"
            print(
                f"[{number}] {query!r}: {body['total_prospects']} prospects "
                f"({body['meta']['candidates_found']} candidates, {platforms} platforms ok) "
                f"in {elapsed:.1f}s | LLM {llm['model']}: {llm['calls']} calls, "
                f"{llm['input_tokens']} in / {llm['output_tokens']} out tokens -> {path.name}"
            )
            time.sleep(1)


if __name__ == "__main__":
    main()
