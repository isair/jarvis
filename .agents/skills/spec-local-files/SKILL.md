---
name: spec-local-files
description: 'Use for changes or reviews involving localFiles operations, home-directory confinement and listing limits.'
paths:
  - src/jarvis/tools/builtin/local_files.py
  - tests/tools/builtin/test_local_files*.py
---

# Local files tool

`localFiles` reads, writes, appends, lists and deletes files locally. It does not call an LLM or a network service. Paths are expanded and resolved before use, and the resolved target must be the user's home directory or a descendant.

- `operation` and `path` are required. Supported operations are `list`, `read`, `write`, `append` and `delete`.
- `path` must be a non-empty JSON string. Numbers, booleans, arrays and objects return a correctable error before path resolution or file access. Relative paths, including numeric filenames represented as strings, are supported.
- Write and append require string `content`, which is stored literally as UTF-8. Write creates parent directories.
- Listings use `glob` (default `*`). `recursive` defaults to false and must be a JSON boolean when supplied. Strings, numbers, null, arrays and objects return a correctable tool error without producing a listing.
- False and omitted recursion apply the supplied glob to the target directory. True recursion applies the pattern recursively. Listings show at most 50 sorted entries and report the count of additional entries.
- Listing directory prefixes and each matched entry's parent must resolve within the home directory. Expanded intermediate directories and links are checked before the next pattern component can inspect them, independently of whether the final filename exists. Patterns cannot expose filenames through external parents or directory links. Symbolic link entries in directory listings are labelled `LINK` using metadata that does not follow their targets. In-home parent selectors and directory links retain their matching behaviour. Listing failures return a generic correction hint without external filenames or resolved paths.
- Reads decode a bounded prefix and return at most 10,000 characters, with an explicit truncation marker for longer text. One additional decoded character detects truncation without allocating the whole source. Invalid UTF-8 is replaced.
- Errors return unsuccessful tool results. The reply engine decides how to explain errors or request corrected arguments.
