# Task 7 retention gradient diagnostic

The diagnostic compares two gradient norms on a single diagnostic batch for each method and each LIBERO suite–seed combination. The two suites are OBJECT and GOAL, with seeds 41, 42 and 43. This yields six measurements per method. Each uses four valid current-task examples for the BC term and four successful-history windows for the retention term.

## Measurement point

The stage-start admission check saves the initial state, computes one isolated retention-enhanced update, and saves the resulting state as `one`. It restores that state for the gradient diagnostic. The check restores the original state before production training. These measurements therefore describe a one-update diagnostic at the start of Task 7. They do not estimate the gradient ratio before all updates or its average over training.

## Results

The ratio is the norm of the weighted retention gradient divided by the norm of the current-task BC gradient. The weighted term includes the 0.1 retention coefficient and task support. DEBR also includes its routing term. Its recorded routing penalty was zero in all six diagnostics.

| Method | Smallest ratio | Largest ratio |
| --- | ---: | ---: |
| Gated rollout BC | 0.01810 | 0.14812 |
| DEBR | 1.19e-11 | 2.74e-10 |

A larger gradient norm alone does not establish gradient conflict or explain the full performance difference. Both methods apply the same acceptance tests. The historical score uses each method's retention objective. Each method collects its own histories, so actual history windows and support can differ across methods.

## Reproduction

Run `python -B verify.py` from this directory in the MLR branch. The script recomputes all twelve ratios and checks the diagnostic call sites and gate conditions in the archived source. The DEBR scalars are checked against the existing archived admission records. The gated rollout BC scalars were extracted from the accepted local Task 7 admission records and checked against their per-case file digests before export. The CSV contains only scalar measurements, counts, case identifiers and source digests. No training or simulation occurred during this review.
