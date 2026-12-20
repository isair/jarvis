---
name: spec-local-files
description: "Use when changing or reviewing local file operations and authorised document indexing, retrieval and citations."
paths:
  - src/jarvis/tools/builtin/local_files.py
  - tests/tools/builtin/test_local_files*.py
  - src/jarvis/tools/builtin/document_search.py
  - src/jarvis/memory/document_*.py
  - tests/tools/builtin/test_document_search*.py
  - tests/test_document_*.py
  - tests/fixtures/document_windows_probe.py
---

## File tools

- `localFiles` requires a non-empty string path resolved inside home. Validate every glob prefix and matched parent before inspection. Label links without following targets. Hide rejected names and paths. Require a real boolean for recursion. Cap sorted listings at 50 with overflow count.
- Write and append literal UTF-8 strings. Create parents on write. Decode only a bounded prefix with replacement and flag truncation beyond 10,000 characters.

## Document search

- Without enabled, explicitly granted folders, do no indexing or embedding. Disabled construction and close create no files. Only regular `.txt` and `.md` entries and resolved targets qualify. Never traverse directory links. Recheck granting root, target and source identity before reads, embedding and final delivery, including revocation during ranking.
- Pin each ancestor relative to its parent. Use POSIX no-follow descriptors or Windows handles with kernel reparse rejection. Enumerate through pinned directories. Read only from the verified regular-file handle. Path checks alone race replacement. Close every handle on all exits.
- Enforce `IndexLimits` across traversal, inference and cache. Cap calls by remaining deadline. Admit and publish whole files only, atomically with identity and normalised vectors in an independent SQLite index. Skip oversized files without starving smaller ones. Evict revoked, deleted or incompatible entries. Never publish cancelled work.
- Return at most ten local matches with path, lines and excerpt as fenced, angle-escaped JSON data. Preserve citations and completeness outside digested prose. Report partial reasons even on empty searches. Cancellation or query embedding failure is unsuccessful.
