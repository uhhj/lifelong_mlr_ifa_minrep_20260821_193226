# Archived LIBERO checks for DEBR

This is a read-only recomputation from accepted scalar records. It uses the original order, OBJECT and GOAL, and seeds 41, 42 and 43. No training, policy evaluation, new selection, or trajectory sampling took place. Run `python check.py` from this directory to compare against `summary.json`. The option `--print` emits the reconstructed data.

## Paired AUC differences

Differences are in percentage points, in seed order. The aligned comparator is the Random row of the [aligned selection diagnostics](../debr_ex_diagnostics_20261227/per_seed.csv). The archived DEBR AUC agrees across the [gated BC comparison](../gated_rollout_bc_20261229/final/per_seed.csv) and [equal-weight replication](../q1_user_resume_20261109/FINAL_REPORT.md).

|Suite|DEBR minus aligned|DEBR minus gated BC|DEBR AUC (%)|Equal-weight AUC, first / repeat (%)|
|---|---|---|---:|---:|
|OBJECT|+5.73, +6.98, +0.10|+21.04, -3.65, +4.58|86.49|87.88 / 81.74|
|GOAL|0.00, +15.73, +6.56|+1.56, +9.38, -1.04|87.26|76.04 / 82.92|

Both equal-weight comparisons reuse the same DEBR runs. The ordering reverses on OBJECT. GOAL seed 41 retains unit support on all three earlier tasks yet has different outcomes across runs. The mean gaps include variation from the training and collection paths. Three training seeds support descriptive comparisons only.

## Demonstration selection and execution supervision

Within the [same-batch selector study](../debr_ex_diagnostics_20261227/REPORT.md), the EX increment with RA minus the EX increment with Random is +3.92 points on OBJECT and +2.64 on GOAL. The corresponding repeated CADL means are 80.42% and 81.04%. The earlier CADL means of 85.00% and 82.50% come from a separate batch. All differences between those two CADL batches come from seed 41.

Relative to K-Center, RA increases the dense-quartile selection rate by 4.87 and 5.01 points, using the tenth-neighbor definition. Its mean coverage radius lies between those of K-Center and Random on both suites. The selected-component cost changes from 0.02786 to 0.03374 on OBJECT and from 0.04933 to 0.04811 on GOAL when EX is added to RA. A uniform cost reduction cannot explain the interaction.

For the [archived GOAL seed 42 example](../goal_ra_coreset_seed42/completion/final_evidence/ra_coreset/storage), selection took 2.89, 2.19, 2.56, and 18.84 seconds for Tasks 6 to 9. The timer includes the K-Center pass and data handling. All four selections insert exactly the missing anchors. This example cannot establish the relative performance of a seeded alternative.

## Gates, costs, and later gradients

All 18 archived stage-level probe sets contain 64 current windows and eight per earlier incremental task. Each OBJECT run uses 9,100 blocks over three stages. Each GOAL run uses 6,700. Per-run physical optimizer calls including discarded candidates are 195,300 and 142,200, compared with 105,500 and 76,100 committed steps. The matched CADL runs have the same counted training steps as the corresponding DEBR physical calls.

The stored epoch timers sum to means of 7.37 and 4.06 hours for DEBR and 2.71 and 1.97 hours for matched CADL, respectively. These are descriptive totals from separate runs with no hardware adjustment. Epoch timers exclude collection and other work outside the timed loops. They cannot establish an end-to-end runtime ratio or peak memory.

The [diagnostic routine](../support_gate_full_s_object_20261028/seed41/fork_tools.py) measures the weighted retention and current BC gradients at the same state. For each DEBR run, take one diagnostic at epochs 50 and 100 (indices 49 and 99) of Tasks 7, 8 and 9. The median norm ratio as a percentage is 0.00494% on OBJECT and 0.01647% on GOAL. The retention versus BC cosine is negative at 9 of 18 and 6 of 18 points, respectively. These repeated observations are dependent. Comparable later gated BC gradients were unavailable in the reviewed archive. The [initial diagnostic](../task7_retention_diagnostic_20261230/REPORT.md) concerns a different question, the behavior of each objective before the first weight change.
