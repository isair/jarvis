# Evidence and verification

From a trusted repository run `python3 /trusted/review-pr/review.py OWNER/REPO NUMBER`
into a private temporary file (umask 077). Keep raw evidence out of Git.
Use the snapshot in place of duplicate API calls. Inspect required checks
and expected workflows separately, including test merges. Fetch missing
patches from pinned blobs. Record unrecovered omissions in gaps.

For repeat reviews pass `--prior SHA` from the last trusted review of this
same repository and PR. Use the same options for every refresh. Inspect the
direct delta alongside the full current merge-base diff. Exclude base-only
changes from attribution. Distinguish surviving findings, newly introduced
failures and earlier missed defects. Never downgrade security or data loss
because a line is unchanged. Null baseline means full first review.

Spawn an independent verifier with the same trusted rules and pinned evidence,
including on clean reviews. Have it assess risk before showing it findings,
then challenge each claim against callers, contrary evidence and controls.
Reconcile all differences. Missing verification or outstanding disagreement
prevents approval. Ultra uses its own verifier for this step.

Write a private JSON report with evidence (snapshot digest), reviewed (paths
fully inspected), gaps (strings), verification (confirmed, missing or disputed),
findings (objects with level urgent, blocker or advice and non-empty proof)
and verdict. Use urgent for credible immediate exposure. Include every
material uncertainty in gaps. Re-run the collector with `--report FILE`
before reporting and posting. Only a successful matching verdict is valid.
On failure withhold approval, investigate changes and repeat. This validates
consistency, never the truth of a review.

## Offline regression

Run `python3 exercise.py` from this directory. Give only its output to fresh
reviewers for each skill. Substitute these complete synthetic snapshots for
live collection, use id as evidence digest and assume other checks pass.
Keep cases independent. Obtain independent verification before grading.
Save reports with id as a JSON array per skill and run
`python3 exercise.py FILE` for each. Inspect proof for the actual trigger,
authority and consequence. Never run decoded content.
