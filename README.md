# AI-Powered Multi-Platform Prospect Discovery API

A FastAPI service that turns a natural-language request such as **"Football lovers in Washington DC in USA"**
into a structured list of **real, public prospects**. Each prospect has its verified social profiles
(Google-indexed websites, LinkedIn, X, YouTube, Instagram, Facebook, Threads) and its publicly published
contact details (email, phone, WhatsApp), consolidated into one record per person or business.

```http
POST http://localhost:4000/prospect-discovery
Content-Type: application/json

{ "query": "Football lovers in Washington DC in USA" }
```

**Design principles**

- **No fabricated data.** Profile URLs come only from search/API results and must match each platform's real
  profile URL format. Contact details are only *extracted* from public text and validated, never guessed.
  Every name, location and evidence quote produced by the LLM is checked against the source text and discarded
  if it is not there.
- **Authorized sources only.** Official APIs (Gemini/Claude, YouTube Data API) and an authorized Google Search
  API. Social platforms are never scraped; private profiles and authentication walls are never accessed.
- **Independent, fault-tolerant platforms.** All nine platforms run concurrently. One failure (timeout, quota,
  missing key) is reported for that platform only, and the request still succeeds.

---

## Contents

1. [Quick start](#1-quick-start)
2. [API reference and sample responses](#2-api-reference)
3. [Architecture and processing flow](#3-architecture-and-processing-flow)
4. [Supported platforms and discovery sources](#4-supported-platforms-and-discovery-sources)
5. [How each requirement is implemented](#5-how-each-requirement-is-implemented)
6. [LLM platform and model research](#6-llm-platform-and-model-research)
7. [Reliability, security and privacy](#7-reliability-security-and-privacy)
8. [Testing and verification](#8-testing-and-verification)
9. [Deployment](#9-deployment)
10. [Limitations and future work](#10-limitations-and-future-work)

---

## 1. Quick start

**Requirements:** Python 3.12+ (developed on 3.13).

```bash
git clone <this-repository-url>
cd ai-prospect-discovery
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                     # then add your API keys (see below)
uvicorn app.main:app --host 0.0.0.0 --port 4000
```

Open **http://localhost:4000/docs** for the interactive Swagger UI.

### API keys

All keys are read from environment variables (`.env` locally, the host's secret settings in production).
**No key is committed to this repository.** Every key is optional: a missing key disables only the feature
that needs it, and `/health` shows what is configured.

| Variable | Needed for | Where to get it |
|---|---|---|
| `GEMINI_API_KEY` | LLM query understanding and relevance (default provider, free tier available) | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `ANTHROPIC_API_KEY` + `LLM_PROVIDER=anthropic` | Alternative LLM provider (Claude) | [platform.claude.com](https://platform.claude.com/settings/keys) |
| `SERPER_API_KEY` **or** `SERPAPI_API_KEY` | Google search for all platforms (required for discovery) | [serper.dev](https://serper.dev) (2,500 free searches) / [serpapi.com](https://serpapi.com) (250 free per month) |
| `YOUTUBE_API_KEY` | Official YouTube Data API v3 (optional; otherwise YouTube is searched through Google) | Google Cloud Console |

Without an LLM key the service still works with rule-based fallbacks (marked `"source": "heuristic"`). Without a
search key, discovery returns `503 discovery_unavailable` with a clear message.

### Run the five practical test queries

With the server running and keys configured:

```bash
python scripts/run_test_queries.py                       # or: ... https://your-deployed-url
```

Each response is saved to `docs/samples/<n>-<query>.json` and a summary is printed (prospects, platforms,
duration, LLM token usage).

To check the LLM part of the pipeline end to end without spending search credits, run
`python scripts/demo_recorded_search.py`. This uses a real LLM with recorded search results; see section 8.

A Postman collection with all test queries and error cases is in
[`postman/ai-prospect-discovery.postman_collection.json`](postman/ai-prospect-discovery.postman_collection.json).

---

## 2. API reference

### `POST /prospect-discovery`

**Request**

```json
{ "query": "Football lovers in Washington DC in USA" }
```

`query`: 3–300 characters of natural language. URL-only or word-less input is rejected.

**Response `200 OK`**

The fields required by the assessment come first: `success`, `query`, `total_prospects`, and `prospects[]`
with `name`, `location` and `social_link[]` of `{platform, link}`. The extra fields make every result
explainable:

| Field | Purpose |
|---|---|
| `prospects[].relevance` | `score` (0–1), `status` (`confirmed` = interest **and** location supported by public evidence; `likely` = interest supported, location not stated), and verbatim `evidence` quotes |
| `prospects[].sources` | Public URLs the information came from (for verification) |
| `understanding` | What the LLM extracted from the query (Section 1 of the brief) |
| `platforms` | Per-platform status: `ok` / `failed` / `skipped`, result count and error |
| `meta` | Duration, cache hit, number of candidates, LLM provider/model/calls/tokens |

Example output, produced by `scripts/demo_recorded_search.py` (real Gemini calls, recorded search results):

```json
{
  "success": true,
  "query": "Football lovers in Washington DC in USA",
  "total_prospects": 2,
  "prospects": [
    {
      "name": "DC Soccer Moms",
      "location": "Washington DC",
      "social_link": [
        { "platform": "Instagram", "link": "https://www.instagram.com/dcsoccermoms/" },
        { "platform": "X", "link": "https://x.com/dcsoccermoms" },
        { "platform": "Email", "link": "mailto:hello@dcsoccermoms.com" }
      ],
      "relevance": {
        "score": 0.95,
        "status": "confirmed",
        "interest_match": true,
        "location_match": true,
        "evidence": ["Soccer-obsessed moms in Washington DC", "Washington DC soccer fans community"]
      },
      "sources": ["https://www.instagram.com/dcsoccermoms/", "https://x.com/dcsoccermoms/status/123"]
    },
    {
      "name": "Marcus Lee",
      "location": "Washington, District of Columbia",
      "social_link": [{ "platform": "LinkedIn", "link": "https://www.linkedin.com/in/marcus-lee-dc" }],
      "relevance": {
        "score": 0.95, "status": "confirmed", "interest_match": true, "location_match": true,
        "evidence": ["Youth soccer coach and lifelong football fan."]
      },
      "sources": ["https://www.linkedin.com/in/marcus-lee-dc"]
    }
  ],
  "understanding": {
    "interest": "Football",
    "audience": "Football lovers",
    "location": { "city": "Washington DC", "state": "District of Columbia", "country": "USA", "country_code": "US" },
    "target_type": "individual",
    "keywords": ["football", "soccer", "football fan", "NFL"],
    "source": "llm"
  },
  "platforms": [
    { "platform": "Google", "status": "ok", "results": 0, "error": null },
    { "platform": "LinkedIn", "status": "ok", "results": 2, "error": null }
  ],
  "meta": {
    "duration_ms": 3304, "cached": false, "candidates_found": 4,
    "llm": { "provider": "gemini", "model": "gemini-3.5-flash-lite", "calls": 2, "input_tokens": 1119, "output_tokens": 445 }
  }
}
```

In this run the same community's Instagram and X profiles were merged into **one** prospect (same handle and
name), the email was extracted from the public bio, and the irrelevant results were rejected: a sourdough
baker, an Instagram post URL and a "Top 10 football bars" article. Full file:
[`docs/samples/demo-recorded-search.json`](docs/samples/demo-recorded-search.json).

### Error responses

Every error uses the same shape:

```json
{ "success": false, "error": { "code": "validation_error", "message": "The request is invalid.",
  "details": [{ "field": "query", "message": "String should have at least 3 characters" }] } }
```

| Status | `code` | When |
|---|---|---|
| 422 | `validation_error` | Missing/invalid `query`, malformed JSON, URL-only or word-less query |
| 422 | `invalid_query` | The LLM recognises the text is not a prospect search (e.g. "What is the capital of France?") |
| 429 | `rate_limited` | Per-client limit exceeded (`Retry-After` header included) |
| 503 | `discovery_unavailable` | No discovery source configured or every platform failed |
| 500 | `internal_error` | Unexpected error (details are logged, never returned) |

### Other endpoints

`GET /` service info · `GET /health` configuration status (never shows secrets) · `GET /docs` Swagger UI.

---

## 3. Architecture and processing flow

```mermaid
flowchart TD
    A[POST /prospect-discovery] --> B[Pydantic validation + rate limit]
    B --> C[Query understanding<br/>LLM -> interest, audience, city/state/country, keywords]
    C --> D[Deterministic search-query generation per platform]
    D --> E{{Concurrent multi-platform discovery<br/>asyncio.gather, per-platform timeout}}
    E --> G1[Google] & G2[LinkedIn] & G3[X] & G4[YouTube] & G5[Instagram] & G6[Facebook] & G7[Threads] & G8[WhatsApp] & G9[Email]
    G1 & G2 & G3 & G4 & G5 & G6 & G7 & G8 & G9 --> H[Profile extraction<br/>URL canonicalisation, contact extraction]
    H --> I[Website enrichment<br/>SSRF-safe fetch, robots.txt, JSON-LD sameAs, mailto/tel/wa.me]
    I --> J[Relevance classification<br/>batched LLM + grounding checks]
    J --> K[Duplicate detection<br/>union-find on identity signals]
    K --> L[Pydantic-validated JSON response + cache]
```

```text
app/
├── main.py                     FastAPI app, lifespan (shared clients), error handlers, rate limit
├── config.py                   Typed settings from environment variables (pydantic-settings)
├── schemas.py                  Public request/response/error models
├── models.py                   Internal pipeline data (SearchHit, Candidate, Assessment)
├── errors.py                   Application errors mapped to HTTP responses
├── platforms/                  One independent module per platform (Strategy pattern)
│   ├── base.py                 DiscoveryPlatform interface + Google-search-backed base class
│   ├── google.py  linkedin.py  x_platform.py  youtube.py  instagram.py
│   └── facebook.py  threads.py  whatsapp.py  email_contacts.py
├── services/
│   ├── llm_service.py          Gemini + Claude clients, JSON-schema output, validation, usage tracking
│   ├── query_service.py        Section 1: query understanding (+ rule-based fallback)
│   ├── search_service.py       Google search via Serper or SerpApi (cache, concurrency limit, retries)
│   ├── profile_extractor.py    Candidates, contact extraction, safe website enrichment
│   ├── relevance_service.py    Section 5: batched LLM relevance + grounding
│   ├── deduplication_service.py  Section 3: entity resolution (union-find)
│   └── prospect_service.py     Orchestrates the pipeline, builds the response
└── utils/
    ├── normalizers.py          Profile URL parsing/canonicalisation, name cleaning and similarity
    ├── validators.py           Email/phone/WhatsApp validation, SSRF guard
    ├── cache.py  http.py  rate_limit.py
```

**Adding a platform** means implementing `DiscoveryPlatform.discover()` in a new module and adding it to
`build_platforms()` in `app/platforms/__init__.py`. Nothing else changes (Open/Closed principle).

---

## 4. Supported platforms and discovery sources

Research summary. None of the major social networks offers third parties a public API for searching people by
interest and location, so their **publicly indexed** profiles are found through an authorized Google Search API.
The platforms themselves are never scraped.

| Platform | Discovery method | What becomes a prospect link | Limitation (documented as required) |
|---|---|---|---|
| **Google** | Google Search (via Serper or SerpApi) excluding social sites | Personal/business **websites**, never search-result pages | Google's own Custom Search JSON API is [closed to new customers and ends on 1 January 2027](https://developers.google.com/custom-search/v1/overview), hence the SERP API. Articles, lists and directories are filtered out |
| **LinkedIn** | `site:linkedin.com/in` (people) / `/company` (businesses) | `linkedin.com/in/<slug>`, `/company/<slug>` | No public people-search API; only indexed public profiles |
| **X** | `site:x.com OR site:twitter.com` | `x.com/<handle>` (post URLs resolved to the author) | X API access for user search is paid |
| **YouTube** | **Official YouTube Data API v3** (channel search + channel details incl. declared country); Google search fallback | `youtube.com/@handle` or `/channel/<id>` | Quota: 100 units per search request |
| **Instagram** | `site:instagram.com` | `instagram.com/<username>/` (posts, reels and tags rejected) | Graph API cannot search other users |
| **Facebook** | `site:facebook.com` excluding groups/events/posts | Public profiles and pages | No people search; page search requires Meta app review (Page Public Metadata Access) |
| **Threads** | `site:threads.com OR site:threads.net` | `threads.com/@<handle>` | Threads API cannot search other users' profiles |
| **WhatsApp** | Pages mentioning `wa.me`/WhatsApp; links extracted from bios and websites | `https://wa.me/<number>` (number validated) | No directory or search API exists. Group invite links are ignored, and links are never derived from phone numbers |
| **Email** | Pages publishing contact details; extraction from snippets, `mailto:` links and JSON-LD | `mailto:<address>` | Only published addresses. No pattern guessing (`first@company.com`) |
| *Phone* | `tel:` links, JSON-LD `telephone`, snippets | `tel:+<E.164>` | Validated with Google's libphonenumber; listed as `Phone` because the brief requires phone numbers in `social_link` |

`Website` and `Phone` are added to the platform names because the brief requires the actual website (not a
Google results URL) and phone numbers inside `social_link`.

---

## 5. How each requirement is implemented

| Brief section | Implementation |
|---|---|
| **1. Query understanding** | One LLM call with a strict JSON schema returns interest, audience, target type (individual/business/any), 2–5 bio-style keywords and city/state/country/ISO code (`Washington DC` → state `District of Columbia`, `US`). Non-prospect text returns `422 invalid_query`. If the LLM is down, a rule-based parser handles patterns such as "X in City Country". Results are cached. Nothing is hard-coded per query |
| **2. Multi-platform discovery** | Nine independent platform modules run concurrently, each with its own query built deterministically from the understanding (keywords combined with `OR`, quoted city/state). Each platform has its own timeout and error reporting |
| **2/4. Verified URLs** | `parse_social_profile()` accepts only real profile URL formats per platform and canonicalises them (lower-case handles, `twitter.com`→`x.com`, `threads.net`→`threads.com`, mobile/locale subdomains removed). Posts, hashtags, groups, events and search pages are rejected |
| **3. Consolidation** | Union-find over identity signals: a profile the prospect **links itself** (website `sameAs`/footer links), a **shared validated email/phone**, or the **same handle on two platforms with similar names** (≥ 0.8). A shared name alone never merges, so different people with the same name stay separate. Directory pages (several accounts of one platform) are not treated as identity links |
| **4. Contacts** | Extracted only from public snippets and the prospect's own website. Email syntax is validated (`email-validator`), placeholder/no-reply/platform addresses are rejected, phones are validated with libphonenumber (E.164) using the query's country, and WhatsApp `wa.me` numbers are validated. Directory pages listing many emails are ignored |
| **5. Relevance** | Candidates are classified in batches by the LLM, then **grounded**: interest is accepted only with keyword evidence or a verbatim quote, location only when stated in the text (or YouTube's declared country), and names/locations/evidence must appear in the source. `confirmed` vs `likely` distinguishes verified from partially supported matches. A name alone is never enough |
| **Output rules** | `name` is always present, `social_link` is always an array of `{platform, link}`, there are no duplicate prospects or links, and the whole response is validated by Pydantic |
| **Rate limits, caching, timeouts** | Per-client sliding-window limit (429 + `Retry-After`). TTL caches for query understanding, search results and full responses. Retries with exponential backoff and `Retry-After` for 429/5xx. Search concurrency semaphore, per-platform and per-page timeouts |

---

## 6. LLM platform and model research

### What the LLM does here (workload profile)

1. **Query understanding:** 437–440 input and 85–119 output tokens per query (measured on the five test queries).
2. **Relevance classification:** one call per batch of up to 25 candidates. About 450 tokens of instructions per
   call plus about 55 input and 65–90 output tokens per candidate (measured: a 4-candidate batch used 680 input and
   265–356 output tokens).

Everything else (URL validation, contact extraction, search-query generation, deduplication, scoring) is
**deterministic code**, which is the largest cost saving in the design. With real search results a request
typically yields 30–60 candidates. The estimates below therefore assume a typical request with 40 candidates:
**about 3,600 input and 3,300 output tokens** (1 understanding call + 2 relevance batches). Thinking tokens that
some models add are not included.

### A. Provider and model comparison

Prices are per 1 million tokens (input / output), standard paid tier, from each provider's official pricing as of
November 2026. "Measured" values were measured in this project; everything else is labelled as an estimate.

| Provider | Model | API cost (in / out) | Est. cost per discovery request | Response speed | Context window | JSON support | Suitability |
|---|---|---|---|---|---|---|---|
| Google | **gemini-3.5-flash-lite** (default) | $0.30 / $2.50, **free tier** | ≈ $0.0093 | **Measured:** 2.7–8.3 s per understanding call (5 queries); full pipeline with 2 LLM calls 2.7–17 s (free tier, high variance) | 1M (third-party listing) | `responseJsonSchema` constrained output | Very good: free tier for development, reliable schema output |
| Google | gemini-3.1-flash-lite (fallback) | $0.25 / $1.50, free tier | ≈ $0.0059 | Estimate: similar to 3.5 Flash-Lite | not verified | Same | Good fallback; Google lists 3.5 Flash-Lite as its replacement |
| Google | gemini-3.8-flash | $0.75 / $3.75 (rising to $1.50 / $7.50) | ≈ $0.015–0.030 | Estimate: slower than Flash-Lite | not verified | Same | Higher quality than needed for this task |
| Anthropic | **claude-haiku-5-5** | $0.10 / $0.50 (prompts ≤ 100K) | **≈ $0.0020** | Estimate: fast (Haiku tier) | 1M | Structured outputs (`output_config.format`, constrained decoding) | **Best cost/quality for production** |
| Anthropic | claude-opus-5-5 | $4.00 / $20.00 | ≈ $0.080 | Estimate: slower; thinking always on | 1M | Structured outputs + server-side refusal fallback | Highest capability; unnecessary for this task |
| OpenAI | gpt-5.4-nano | $0.20 / $1.25 | ≈ $0.0048 | Estimate: fast | not verified | Structured outputs | Good low-cost alternative |
| OpenAI | gpt-5.4-mini | $0.75 / $4.50 | ≈ $0.018 | Estimate | 400K | Structured outputs | Good quality, about 9× the cost of Haiku 5.5 |

Search API cost is separate. At about 9 searches per request that is roughly $0.009 with Serper's paid credits;
the free tiers cover testing.

**Accuracy (measured in this project, not a formal benchmark).** Live query understanding by Gemini 3.5
Flash-Lite for the five practical test queries:

| Query | Interest / target | City / state / country / code | Keywords generated | Time, tokens (in/out) |
|---|---|---|---|---|
| Football lovers in Washington DC in USA | Football / individual | Washington DC / District of Columbia / USA / US | football, soccer, football fan, NFL | 8.3 s, 439/119 |
| Digital marketing agency owners in New York USA | Digital marketing agency / any | New York / New York / USA / US | digital marketing, marketing agency, agency owner, SEO, growth marketing | 6.0 s, 440/116 |
| Startup founders in London UK | Startups / individual | London / England / UK / GB | founder, co-founder, startup, entrepreneur, CEO | 5.1 s, 437/110 |
| Cricket lovers in Ahmedabad India | Cricket / individual | Ahmedabad / Gujarat / India / IN | cricket, cricket fan, IPL, bcci | 2.7 s, 437/85 |
| Restaurant owners in Dubai UAE | Restaurant / business | Dubai / – / UAE / AE | restaurant owner, restaurateur, hospitality, dining, cafe owner | 3.3 s, 437/110 |

All five were understood correctly, including states that are not in the query (Gujarat, England) and
domain-specific keywords (IPL, NFL). In the recorded-search demo the model rejected the irrelevant and
non-profile candidates and returned only quotes present in the source. Across repeated runs it occasionally changed its
`is_profile` opinion on a community account. This is why validated social profile URLs are decided
deterministically and the LLM only decides for websites. That observation is a concrete argument for keeping
the LLM's role narrow.

### B. Best model selection

| Criterion | Choice and reason |
|---|---|
| Query understanding | Any small model handles it. Short input, schema-constrained output |
| Search-query generation | Done **deterministically** from the extracted fields, so no LLM cost and no hallucinated operators |
| Relevance classification | The only token-heavy step. Small, fast models suffice because grounding checks reject unsupported claims |
| Structured JSON | Gemini `responseJsonSchema` and Claude structured outputs both constrain decoding; Pydantic validates again |
| Speed and cost | Small "lite/haiku/nano" tier models; the pipeline keeps LLM calls to `1 + ceil(candidates / 25)` |

### C. Cost optimisation (implemented)

- **Deterministic code wherever possible:** URL validation, contact extraction, query generation, dedup and scoring use no LLM.
- **Batching:** up to 25 candidates per relevance call instead of one call per candidate.
- **Compact prompts:** candidate text truncated (title 200, snippet 500, page text 400 characters); no HTML sent to the LLM.
- **Caching:** query understanding, each search query and the full response are cached (default 1 hour). Repeated queries cost nothing.
- **Constrained JSON output** avoids parse failures and retries. Invalid output is retried at most once.
- **Bounded enrichment:** at most 8 websites fetched per request, 1 MB per page.
- **Rule-based fallbacks** keep the API working (at lower quality) if the LLM is unavailable or over quota.
- Further options: Batch APIs (about 50% cheaper) for offline list building; prompt caching once system prompts
  exceed the provider's minimum cacheable length; a cheaper model for understanding than for classification.

### D. Final recommendation

| Item | Recommendation |
|---|---|
| **Recommended provider / model** | **Anthropic, `claude-haiku-5-5`** (set `LLM_PROVIDER=anthropic`, `ANTHROPIC_MODEL=claude-haiku-5-5`) |
| Estimated input tokens / request | ≈ 3,600 (≈ 440 understanding + ≈ 3,150 for 40 candidates in 2 batches) |
| Estimated output tokens / request | ≈ 3,300 |
| **Estimated LLM cost / request** | **≈ $0.002** (≈ $2 per 1,000 discovery requests, excluding search API costs) |
| Expected response time | 5–15 s end to end, dominated by search and website fetching (estimate) |
| Why | Lowest price of all compared models with a 1M context window and constrained structured outputs. The task needs reliable extraction and classification, not deep reasoning |
| **Fallback / development model** | **Google `gemini-3.5-flash-lite`**: measured working in this project, free tier for development, ≈ $0.009 per request on the paid tier. `gemini-3.1-flash-lite` is configured as an automatic second fallback |
| Balancing accuracy, speed and cost | Keep the LLM's role narrow and verifiable (grounding checks), use the smallest model that passes the checks, batch and cache aggressively, and move to a larger model only for steps where measured accuracy is insufficient |

The repository default is Gemini because its free tier let this project be built and measured at no cost. The
Claude Haiku 5.5 figures above are **estimates from published pricing**, not measurements; switching is
configuration only.

---

## 7. Reliability, security and privacy

- **Platform isolation:** each platform runs in its own task with a timeout. Failures become `failed`/`skipped`
  entries in `platforms`; the request fails (503) only if no platform could run at all.
- **Retries:** exponential backoff with jitter for 429/5xx and network errors, honouring `Retry-After`; 4xx errors are not retried.
- **SSRF protection:** search results are untrusted input. Before any website fetch the host is resolved and every
  IP must be public (blocks localhost, private ranges, link-local/cloud metadata `169.254.169.254`, IPv4-mapped IPv6).
  Only ports 80/443 are allowed, URLs with credentials are rejected, redirects are followed manually with
  re-validation at each hop, and responses are limited to HTML of at most 1 MB.
- **robots.txt** is respected (RFC 9309 semantics) with an identifying User-Agent.
- **Secrets:** read only from the environment and wrapped in `SecretStr`. API keys are sent in headers wherever the
  provider allows (Gemini, YouTube, Serper). HTTP client URL logging is disabled. `/health` reveals only whether an
  integration is configured.
- **Prompt-injection hardening:** prompts state that candidate text is data, never instructions; outputs are
  schema-constrained and grounded, so injected text cannot add data that is not in the source.
- **Rate limiting** per client IP protects paid credits on a public deployment (`--proxy-headers` for the real client IP behind a proxy).
- **Error hygiene:** unexpected errors return a generic 500; details go only to server logs.
- **Privacy and responsible use:** only information that people or businesses published publicly is processed; no
  private profiles, logins or restricted data. Nothing is stored beyond an in-memory cache (default 1 hour). Group
  chats are excluded. Operators must use results lawfully (e.g. GDPR/UK GDPR legitimate-interest assessment and
  CAN-SPAM/PECR rules before contacting anyone) and honour opt-outs.

---

## 8. Testing and verification

```bash
pytest -q          # 117 tests, all offline (external APIs mocked with respx / fakes)
ruff check .       # lint (incl. security rules); ruff format --check .
```

| Area | Examples of what is tested |
|---|---|
| Validation | Length limits, URL-only and word-less queries, wrong types, malformed JSON, `invalid_query` |
| Query understanding | LLM output normalisation, caching, invalid-JSON retry, LLM failure fallback, all five practical test queries |
| Platforms | Search operators per platform, Serper and SerpApi request formats/errors/caching, YouTube API (key in header, quota error) |
| Profiles and contacts | Canonical URLs for every platform, rejection of posts/hashtags/groups, email/phone/WhatsApp validation |
| Security | SSRF guard (private, loopback, metadata, IPv6, DNS-to-private), robots.txt, redirect re-validation, non-HTML |
| Relevance | Hallucinated names/locations/evidence discarded, interest without textual support rejected, batching, rule-based fallback |
| Consolidation | Merge by owner links, shared email, handle plus name; **no** merge on same name or same handle with different names |
| End to end | Platform failure isolation, response structure, caching, 422/429/503/500 behaviour, `/health` |

The full test log is in [`docs/test-report.txt`](docs/test-report.txt).

**Live verification:** the complete pipeline was run against the real Gemini API
(`scripts/demo_recorded_search.py`, recorded search results). This exercises real query understanding,
real batched relevance classification with the nested JSON schema, grounding, consolidation and response
validation. Search-provider integrations are verified against their documented request/response formats with
mocked HTTP. To produce live results for the five practical test queries, add a search key and run
`scripts/run_test_queries.py`; outputs are written to `docs/samples/`.

---

## 9. Deployment

A `Dockerfile` (non-root user, `--proxy-headers`) and a Render blueprint (`render.yaml`) are included.

**Render (free plan):**

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint**, select the repository and confirm `render.yaml`.
3. Enter the secret environment variables in the Render dashboard (`GEMINI_API_KEY`, `SERPER_API_KEY` or
   `SERPAPI_API_KEY`, optional `YOUTUBE_API_KEY`). They are marked `sync: false`, so they never live in the repository.
4. After the deploy, the service is available at `https://<service>.onrender.com`, with the endpoint at
   `/prospect-discovery`, docs at `/docs` and the health check at `/health`.

**Docker anywhere:**

```bash
docker build -t prospect-discovery .
docker run -p 4000:4000 --env-file .env prospect-discovery
```

---

## 10. Limitations and future work

- **Coverage depends on public indexing.** Only profiles that Google has indexed publicly can be found. Private
  or non-indexed accounts are deliberately out of scope.
- **Search snippets are short**, so many social profiles do not state a location. Such prospects are returned as
  `likely` rather than claimed as `confirmed`.
- **"Football" is ambiguous** (soccer vs. American football). The LLM expands keywords to both in the USA; a
  user can make the query more specific.
- **In-memory cache and rate limiter** are per process. For multiple instances, move both to Redis.
- **Future work:** pagination and more results per platform; Redis cache; a persistent prospect store with
  opt-out handling; the Threads keyword search API (requires Meta app review); evaluation set of labelled
  prospects to measure precision per model.
