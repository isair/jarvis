---
name: spec-diary-db
description: "Use when changing or reviewing diary SQLite, hybrid ranking, index migrations and concurrent vector refresh."
paths:
  - src/jarvis/memory/db.py
  - evals/test_hybrid_retrieval.py
  - tests/test_diary_embedding*.py
  - tests/test_diary_bootstrap*.py
  - tests/test_diary_fallback_index.py
---

- Preserve row IDs across summary upserts. Commit text and FTS together before optional embeddings. Rebuild from live summaries with the migration marker in one transaction. Check completion before taking a writer lock and recheck under lock. Roll back failures, release resources and preserve committed data.
- Capture exact summary plus topics before inference outside locks. Refresh only against matching live text using an atomic conditional write. Stale or deleted sources cannot publish. Commit vector and mapping before exposing in-memory changes. Keep generic vector writes unconditional.
- Share indices only among live owners of the same resolved file and compatible dimension. Isolate in-memory stores. Reject wrong dimensions, non-finite or zero vectors before replacement. Skip corrupt rows independently.
- Rank live rows by weighted reciprocal ranks (vector 0.6, keyword 0.4, offset 60, shared ranks for ties), then ID. Keep Unicode FTS operators intact. Fall back to BM25 without vectors and recency without a usable query. Exercise concurrent owners, rollback and `evals/test_hybrid_retrieval.py`.
