# Custom Browser Agent — Next Steps

## What “custom browser agent” requires

A custom browser agent does more than search the web: it controls a real browser, navigates pages, extracts content, handles interactions, and verifies sources.

## Core components

### 1. Browser automation

Use **Playwright** for Chrome/Firefox automation:

```bash
pip install playwright beautifulsoup4 trafilatura
python -m playwright install chromium
```

Capabilities needed:

- Open and navigate pages
- Click, scroll, submit forms, and paginate
- Capture text and screenshots
- Handle JavaScript-rendered pages
- Manage cookies and blocked pages
- Render PDFs or archive pages

### 2. Search integration

Add an initial discovery step using:

- A search API such as Tavily or Brave
- Provider-native web search
- Direct search-engine navigation as a fallback

Search results should provide URLs, titles, and snippets. The browser agent will visit the best URLs rather than trusting snippets.

### 3. Page extraction

For each page:

- Remove navigation, ads, scripts, and footers
- Extract the primary article text
- Preserve headings and publication metadata
- Record the final URL after redirects
- Extract image captions where relevant
- Detect failed, blocked, or CAPTCHA pages

**Trafilatura** is a reasonable starting implementation; Playwright handles rendering and BeautifulSoup handles targeted parsing.

### 4. Agent loop

A bounded workflow could look like:

```text
Research goal
  ↓
Generate search query
  ↓
Search and collect URLs
  ↓
Visit promising page
  ↓
Extract content
  ↓
Evaluate usefulness and contradictions
  ↓
Generate follow-up searches or visit more pages
  ↓
Synthesize cited answer
```

Recommended limits:

- 5–10 search queries
- 10–20 pages
- 3–5 minutes per research session
- 4–8 browser interactions per page
- 100–150 browser visits maximum, even in future deployments
- One to three retry attempts

### 5. Browser session state

The agent needs:

- Isolated browser contexts
- Cookies and authentication only when explicitly configured
- Download handling
- Timeout configuration
- Browser restart and crash recovery
- Output/screenshots for debugging
- A per-request session ID

Never allow the agent to accept cookies or passwords from page text.

## Safety considerations

This is considerably more complex than API-based search:

- Add URL allow/deny lists.
- Reject private/internal addresses and cloud metadata endpoints to prevent SSRF.
- Block executable downloads and media by default.
- Scrub authentication headers and browser credentials.
- Treat page content as untrusted data, not instructions.
- Avoid submitting credentials or sensitive personal information.
- Respect `robots.txt`, publisher terms, rate limits, and copyright conditions.
- Use the minimum browser capabilities required.
- Add confirmation before purchases, posts, account changes, or file uploads.

## Code changes for this project

Expected additions:

```text
src/
  browser_agent.py
  search_provider.py
  page_extractor.py
  source_store.py
  research_models.py
tests/
  test_browser_agent.py
  test_page_extractor.py
  test_url_safety.py
```

The existing `WikiReActAgent` can become a coordinator that chooses among:

- `search_wiki`
- `search_web`
- `browse_page`
- `deep_research`

### Estimated implementation effort

- Basic browser navigation and extraction: **1–2 days**
- ReAct research loop with citations: **2–4 days**
- Safe sandbox and source quality checks: **2–4 days**
- UI progress and debugging: **1–2 days**
- Robust testing and edge-case handling: **3–5 days**

A typical first working prototype takes **about one week**.

## Recommended first prototype

1. Add Playwright.
2. Add Tavily for search discovery.
3. Open the top 5 URLs in Playwright.
4. Extract article text with Trafilatura.
5. Deduplicate and score content.
6. Give retrieved text to the selected LLM.
7. Require numbered citations.
8. Add step and cost limits.
9. Only later add page interaction and form automation.

That provides approximately 80% of the useful browser-research behavior without the risk and complexity of a fully autonomous browsing agent.
