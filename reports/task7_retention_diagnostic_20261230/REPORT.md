# Task 7 retention gradient diagnostic

The diagnostic compares two gradient norms on a single diagnostic batch for each method and each LIBERO suite–seed combination. The two suites are OBJECT and GOAL, with seeds 41, 42 and 43. This yields six measurements per method. Each uses four valid current-task examples for the BC term and four successful-history windows for the retention term.

## Measurement point

At the start of Task 7, the diagnostic uses the initial policy weights. The trial branch makes one optimizer call at a learning rate of zero. The call advances optimizer state, the scheduler and the history sampling cursor while leaving the policy weights unchanged. The reported ratios describe this one diagnostic batch per method and case. They cannot characterize the entire training trajectory.

The initial audit identified the optimizer call but missed the zero starting rate. The following checks establish the distinction between a call and a change in weights.

1. Each worker sets up a new task optimizer and scheduler. In `gate_admission.py`, the trial starts from the initial state, saves the state after one call as `one`, then restores `one` for `directional_diagnostic`. The admission check restores the complete initial state before the training loop reads the first learning rate.
2. In `updates.py`, the optimizer runs before the scheduler advances. All 12 Task 7 epoch-zero records show `lr_first = 0.0`. The first epoch ends at 0.0000454 for OBJECT and 0.0000278 for GOAL, consistent with 227 and 139 steps of a 500-step linear warmup to 0.0001. The starting rate follows from the recorded training state and the exact state restoration checks. No direct before-and-after weight comparison was recorded for this trial.
3. The step counter is an input to history sampling in `memory.py`. Replacing the diagnostic with a fresh call at the initial cursor could change the sampled windows. The measurements come from the admission records.

## Results

The ratio is the norm of the weighted retention gradient divided by the norm of the current-task BC gradient. The weighted term includes the 0.1 retention coefficient and task support. DEBR also includes its routing term. Its recorded routing penalty was zero in all six diagnostics.

| Method | Smallest ratio | Largest ratio |
| --- | ---: | ---: |
| Gated rollout BC | 0.01810 | 0.14812 |
| DEBR | 1.19e-11 | 2.74e-10 |

A larger gradient norm alone does not establish gradient conflict or explain the full performance difference. Both methods apply the same acceptance tests. The historical score uses each method's retention objective. Each method collects its own histories, so actual history windows and support can differ across methods.

## Reproduction

Run `python -B verify.py` from this directory in the MLR branch. The script recomputes all twelve ratios and checks the diagnostic call sites and gate conditions in the archived source. The DEBR scalars are checked against the existing archived admission records. The gated rollout BC scalars were extracted from the accepted local Task 7 admission records and checked against their per-case file digests before export. The CSV contains only scalar measurements, counts, case identifiers and source digests. No training or simulation occurred during this review.

Run `python -B verify_timing.py` to check the archived call order, the six DEBR epoch logs and the exported learning rates in `timing.csv`. With the accepted rollout BC records available, add `--rbc-evidence DIRECTORY` to check all six rollout epoch, admission and schedule records against the source digests and the worker files against the case locks. The schedule digest field is empty for DEBR, whose learning rates come from the archived epoch logs.
