---
name: spec-fetch-meals
description: 'Use for changes or reviews involving fetchMeals date ranges, meal retrieval and nutrition totals.'
paths:
  - src/jarvis/tools/builtin/nutrition/fetch_meals.py
  - tests/tools/builtin/nutrition/test_fetch_meal*.py
---

# Meal retrieval specification

`fetchMeals` returns meal records and nutrition totals for an inclusive UTC
range. Optional `since_utc` and `until_utc` string fields accept ISO timestamps.
Bounds with Z, an offset or a space separator are converted to the stored UTC
format. Naive bounds are interpreted as UTC, as named by the public fields.
Model-facing bounds declare the standard `date-time` format so relative
calendar requests can use clock-grounded step resolution. Direct boundary
normalisation retains the documented ISO variants. The model-facing descriptions
state that both bounds are inclusive. A full calendar day ends at its final
instant in the requested calendar time zone, converted to UTC, so a record
at the following day’s midnight remains excluded.

Absent or empty upper bounds resolve to the current UTC instant. Absent or
empty lower bounds resolve to one day before the resolved upper bound.
Invalid or unrepresentable UTC timestamps, non-string bounds, non-object
arguments and reversed ranges fail explicitly; they do not produce a successful empty-intake result.

The database stores UTC ISO timestamps with automatic microsecond precision.
The normalised lower bound uses that format, and the upper bound includes an
explicit microsecond fraction so whole-second end instants include stored rows
with or without a zero fraction. Records after the end remain excluded.

The raw result lists each meal ID, description and estimated nutrition, plus
meal count and totals. No model inference occurs in this tool. An empty valid
range returns a successful zero-meal summary. Important range, count and
validation outcomes use nutrition debug logs.

Missing, invalid, non-finite and negative nutrition amounts are unavailable,
not zero. Each nutrient total sums its available estimates and labels partial
coverage with the number of estimated meals. A nutrient with no usable estimates
is unavailable when meals exist; an empty range retains zero totals. Explicit
zero amounts remain valid estimates. Logging and retrieval share the same amount
normalisation. Unrepresentable aggregate totals are unavailable. Debug logs
include per-nutrient estimate coverage without meal descriptions.
