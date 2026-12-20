---
name: spec-nutrition
description: "Use when changing or reviewing meal logging eligibility, nutrition estimates, UTC retrieval and deletion."
paths:
  - src/jarvis/tools/builtin/nutrition/log_meal.py
  - tests/tools/builtin/nutrition/test_log_meal*.py
  - src/jarvis/tools/builtin/nutrition/delete_meal.py
  - tests/tools/builtin/nutrition/test_meal_deletion*.py
  - src/jarvis/tools/builtin/nutrition/fetch_meals.py
  - tests/tools/builtin/nutrition/test_fetch_meal*.py
---

- `logMeal` accepts a single optional meal string. Use the redacted utterance when absent. Fence actual request and derived description separately. The actual request wins. Require an explicit recording request, the user's own intake or a bare meal. Advice, denial, future plans and others' food cannot authorise writes.
- Require a valid FAST eligibility decision. Fail closed on unknown, malformed or oversized inputs. A negative decision or extraction `NONE` ends without writes or retries. Accept one object or singleton object array. Prepare the same description for storage, confirmation, references and coaching. A committed insert is final even if coaching fails.
- Keep explicit zero. Treat negative, boolean, non-finite and missing values as unavailable. Bound confidence to [0,1]. Label partial totals by nutrient. Include recorded IDs and counts. Empty valid ranges return zero. Bad bounds fail.
- `fetchMeals` normalises inclusive UTC bounds including fractional seconds. Default to the preceding day ending at the supplied upper bound or now. Convert full days in the requested zone, excluding next midnight.
- `deleteMeal` accepts exactly one positive ID or literal case-sensitive description. Numeric descriptions require `meal_description`. Atomically delete only a unique match. On ambiguity retrieve IDs. Never guess latest. Use bound SQL and omit meal text from logs.
