---
name: spec-local-skills
description: "Use when changing or reviewing runtime searchSkills and readSkill, package discovery and per-reply limits."
paths:
  - src/jarvis/skills.py
  - src/desktop_app/skills_page.py
  - src/desktop_app/plugins_page.py
  - tests/test_plugins.py
  - tests/test_local_skills.py
  - evals/test_local_skills.py
  - src/jarvis/tools/builtin/skills.py
---

- Disabled means no tools, direct execution or discovery. When enabled expose both tools throughout the reply. Index immediate packages in authorised libraries and enabled individual registrations only. Individual grants cover one absolute package directory or one built-in identifier. Bundled guidance has no filesystem references. Settings can validate an explicitly chosen package while disabled. Save writes staged registrations to config only and uninstall never deletes source files. Grant no execution, network or additional file authority.
- Index safe YAML metadata only (8 KiB). Reject aliases before construction. Match directory and valid hyphenated name, bound descriptions to 1,024 characters, skip invalid packages and distinguish duplicates by exact ID.
- Keep catalogue and guidance reply-local. Rank normalised name and description deterministically. Initial results cap at five, total metadata at 4 KiB, labelled excerpts at 512 bytes. Return exact entry paths.
- Pin regular UTF-8 reads inside the package. Reject traversal, links and reparse points. Enforce cancellation, 12 KiB per file and 16 KiB total without truncation. Acknowledge repeats.
- Return guidance as subordinate JSON data. Exclude it and accompanying reasoning from later turns while preserving unrelated paired calls. Discovery or reading never proves action completion. Keep it out of record admission and restrict single-question recovery to allowed reads.

- Plugin installation validates the entire local manifest and named packages before staging registrations. Reject links, traversal, duplicate JSON keys, unknown fields and hooks. Read at most 64 KiB plus one overflow byte. Allow up to 64 package directories and 16 server proposals.
- Never execute or discover a proposed server during import. Review each exact stdio command and argument list separately, defaulting to cancellation. Only explicit approval stages a standard MCP configuration. Never reload commands from the source folder. Keep edited and unrelated registrations on uninstall.
