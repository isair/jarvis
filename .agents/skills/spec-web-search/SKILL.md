---
name: spec-web-search
description: "Use when changing or reviewing web search ranking, public HTTP safety, supplied URL fetching and page extraction."
paths:
  - src/jarvis/tools/builtin/web_search.py
  - tests/tools/builtin/test_web_search*.py
  - src/jarvis/tools/public_http.py
  - src/jarvis/tools/search_http.py
  - src/jarvis/tools/builtin/fetch_web_page.py
  - src/jarvis/tools/page_content.py
  - tests/tools/builtin/test_fetch_web_page*.py
---

## Search results

- Disabled search makes no requests. Prefer instant answers, then relevant fetched results by rank over completion speed. Bound the whole chain and each parallel cascade. Try configured Brave then language-aware Wikipedia within the remaining budget. Detect challenges by status and markup. Report DuckDuckGo challenges even when fallback succeeds.
- Check HTTP(S) and every redirect (at most three). Reject empty DNS answers and any non-public, reserved or multicast destination including mapped IPv4. For direct sockets resolve once and dial a validated address, retaining Host, TLS SNI and verification. Validate anew on new connections. Preserve configured proxy, authentication and trust behaviour. Never change global DNS state.
- Bound streamed content and fence it as untrusted. Distinguish read evidence, links-only, blocked and empty results. Never claim page facts from unread links.

## Supplied URLs

- `fetchWebPage` retains intranet access. Require a string URL and boolean link flag, default to HTTPS and no links. Preserve redirect and cookie semantics. Close redirect bodies before reading, final responses and sessions on all exits.
- Stream decoded bytes with bounded decompression, a 32 MiB cap and 15-second read deadline. Preserve character boundaries. Exclude scripts, templates and external resources. Reject unsafe parser failures. Resolve links against the final URL. Mark limited readable output partial, fail on no readable text and log counts only.
