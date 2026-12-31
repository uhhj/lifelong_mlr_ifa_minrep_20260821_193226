# Four-row CADL contrast and timing checks

The selected rows use the aligned Random, RA and Random_EX series from the [selector records](../debr_ex_diagnostics_20261227/per_seed.csv) and the historical standard-budget C series from the accepted [OBJECT](../support_gate_full_s_object_20261028/final_readonly_20261029_201235/PRIMARY_C_COMPARISON.md) and [GOAL](../support_gate_full_s_goal_20261029/final_readonly_20261030_111546/PRIMARY_C_COMPARISON.md) records. This is a cross-batch descriptive contrast. The historical C row and the three controls do not form a common execution batch.

Run `python check.py` for a read-only verification of the [summary](summary.json). The script checks 4,800 episode entries for these four arms across two suites, three seeds and ten stage–task cells per run. It reads archived outcome indicators and metadata only. No training, rollout or model evaluation was performed.

## Decomposition

For each suite and seed, subtract the EX increment at Random from the EX increment at RA. Weight each cell for stage s and task t by 1 / [4 × (10 − t)] with 6 ≤ t ≤ s ≤ 9. The diagonal s = t measures the acquisition cells' contribution to the sequence score. The later contribution uses s > t. Those later success rates reflect both initial performance and change since acquisition. They do not directly measure forgetting. No cells were inferred from a plotted curve.

|Suite|EX at Random|EX at RA with historical C|Total contrast|Acquisition cells|Later cells|Task 9 acquisition alone|
|---|---:|---:|---:|---:|---:|---:|
|OBJECT|−1.2153|+7.2917|+8.5069|+8.7153|−0.2083|+7.9167|
|GOAL|−1.2153|+2.8819|+4.0972|+0.1042|+3.9931|−1.2500|

Values are percentage points before display rounding. The last column is part of the acquisition column. Individual contrasts for seeds 41, 42 and 43 are +19.90, −2.19 and +7.81 on OBJECT and +14.38, +4.06 and −6.15 on GOAL. Both suites have two positive seed contrasts out of three. The OBJECT result is concentrated in the last task, whose acquisition cell receives one quarter of the AUC weight.

The [previously archived verification](../debr_ex_diagnostics_20261227/REPORT.md) compares this historical C series with a separate repetition. Seed 41 accounts for the change in mean AUC on each suite. The other two seeds agree in all binary outcomes. The common-batch contrast and this descriptive four-row contrast answer different questions. The latter includes between-batch variation, and the observed separation does not identify a unique causal mechanism.

## Timing interpretation

The [OBJECT seed 42 profile](../support_gate_full_s_object_20261028/PERFORMANCE_REPORT_20261029.md) sampled the main training thread during Task 8. Capturing, restoring and checking full training states accounted for 2,428 of 5,999 samples (40.47%). Fixed probes accounted for a further 383 samples (6.38%). This slice predates a [validated state-copy change](../support_gate_full_s_object_20261028/FINAL_REPORT.md) used for OBJECT seed 43 and GOAL. The Task 6 epoch loop alone took 26.91, 16.29 and 8.55 minutes across OBJECT seeds, before candidate comparisons began. The observations cannot assign the full variation to host load, gating or state copying.

The [measured costs](../debr_training_costs_20261231/REPORT.md) give per-suite means. The mean percentage of job time in the collection timer was below 2% for each suite. This statement applies to averages. No full-run GPU peak or inference latency was established by these records.
