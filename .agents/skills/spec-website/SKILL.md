---
name: spec-website
description: "Use when changing or reviewing public website content, static build, accessibility and Pages publishing."
paths:
  - website/**
  - .github/workflows/public-site.yml
  - .github/workflows/website-checks.yml
  - tests/test_public_website.py
---

- Build complete HTML from `site.json` with the standard library and curated public assets only. Exclude runtime imports, user stores, tracking and external scripts or fonts.
- State real limitations, network dependencies and personal versus commercial licensing. Keep structured data consistent with visible content. Check unique metadata, HTTPS canonical URLs, sitemap and project paths under the configured base. Exclude credentials, query, fragment and traversal.
- Verify keyboard navigation, skip focus, image alternatives, narrow layouts and reduced motion. Reject symlinks, foreign output or manifest drift on rebuild.
- Validate PRs without deployment credentials. Publish only from main, including manual dispatch, with minimal Pages/OIDC permissions. Only successful promotion dispatches application and site publication.
