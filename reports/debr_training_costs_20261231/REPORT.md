# DEBR training costs and CADL interaction diagnostics

This audit uses accepted LIBERO metadata for Tasks 6–9 and seeds 41–43. It reads no model or demonstration payloads and initiates no training or evaluation. Run `python check.py` in this directory to verify [the archived scalars](summary.json). The `--print` option displays the recomputation.

## Elapsed training time

Each entry is a per-run mean ± sample standard deviation over three seeds. The [OBJECT](../support_gate_full_s_object_20261028/FINAL_REPORT.md) and [GOAL](../support_gate_full_s_goal_20261029/FINAL_REPORT.md) DEBR runs are compared descriptively with [matched CADL](../equal_optimizer_budget_cs_two_suites_20261030/FINAL_REPORT.md). Both arms made 195,300 production optimizer calls on OBJECT and 142,200 on GOAL. Runs occurred in separate batches. Machine load and implementation speed can vary.

|Suite|Method|Training job (h)|Epoch loops (h)|Timed rollout collection (min)|Other time (min)|
|---|---|---:|---:|---:|---:|
|OBJECT|Matched CADL|2.92 ± 0.08|2.71 ± 0.07|0|12.98 ± 0.29|
|OBJECT|DEBR|7.71 ± 1.71|7.37 ± 1.59|6.16 ± 2.37|14.07 ± 4.89|
|GOAL|Matched CADL|2.20 ± 0.12|1.97 ± 0.11|0|13.43 ± 0.61|
|GOAL|DEBR|4.30 ± 0.10|4.06 ± 0.08|4.91 ± 1.72|9.57 ± 0.62|

The serial controller recorded each training job launch. The next job launch bounds its end. For the final training seed the next job starts formal evaluation. This includes launch, stage setup, checkpointing, collection and short handoff intervals. For the two controller transitions, the next launch follows the recorded natural exit by less than one second. External feature preparation, previously prepared demonstration buffers, base pretraining and the 200 formal evaluation episodes per run are outside these intervals.

The [collection timer](../support_gate_full_s_object_20261028/seed41/collect.py) covers batched environment initialization, interaction and memory construction for ten attempts per stage. Subprocess startup and prechecks before the internal timer count toward other time. Other time is the elapsed interval minus the recorded epoch and collection timers. The mean within-run share of timed collection is 1.30% on OBJECT and 1.90% on GOAL. These measurements describe parallel simulation and provide no physical robot timing.

## GPU observation and replay memory

A [training slice](../support_gate_full_s_object_20261028/PERFORMANCE_REPORT_20261029.md) from OBJECT seed 42, Task 8 has 60 device-wide memory samples spanning 118.1 seconds. All show 2,124 MiB in use. A full-run peak and a matched process-level overhead are unavailable from these samples.

For an explicit FP32 accounting convention, each demonstration latent has 8 × 4 × 512 values. Successful histories have 1–8 frames of 4 × 512 values each plus two 7-dimensional Gaussian parameters per window. For a history of length L, this gives 4 × (2,048 L + 14) bytes. The [history reader](../support_gate_full_s_object_20261028/seed41/memory.py) checks the latent dimensions. Demonstration manifest hashes are verified against DEBR's training inputs. The first three saved demonstration sets are checked against the subsequent stage. The final demonstration count uses the corresponding archived RA-Coreset selection, and the final success memory includes Task 9. Task 9 has no subsequent update in this sequence.

|Suite|Point in sequence|Demonstration windows|Latents (MiB)|Success windows, mean|Success latents and Gaussian references (MiB)|
|---|---|---:|---:|---:|---:|
|OBJECT|Entering Task 9|2,301|143.81|294.33|18.10 ± 2.00|
|OBJECT|After Task 9|2,961|185.06|413.67|25.46 ± 1.73|
|GOAL|Entering Task 9|1,396|87.25|371.00|22.19 ± 0.79|
|GOAL|After Task 9|2,381|148.81|473.00|28.53 ± 0.82|

These are logical payload estimates. They exclude expert action labels, identifiers, task scales, masks, auxiliary data, metadata, file overhead and transient training state. No serialized file size or GPU peak is inferred.

## Selector and execution-supervision interaction

The [same-batch selector study](../debr_ex_diagnostics_20261227/REPORT.md) provides a balanced subset of 24 runs, with two suites, three seeds, Random or RA-Coreset, and EX off or on. The calculations use the same-batch RA_EX arm (80.42% and 81.04% mean AUC). The earlier CADL series (85.00% and 82.50%) remains separate.

For every suite and seed, compute the AUC change with EX at RA-Coreset minus the AUC change with EX at Random. Each success cell after stage s on task t carries weight 1 / [4 × (10 − t)] for 6 ≤ t ≤ s ≤ 9. Summing the weighted contrast for s = t and for s > t gives the two contributions below. The first uses the AUC weights and differs from equally weighted FWT. Later cells depend on initial acquisition as well as changes that follow. Reported values are percentage points, calculated before rounding.

|Suite|EX at Random|EX at RA|Interaction, mean ± SD|At acquisition|Later evaluations|Positive seeds|
|---|---:|---:|---:|---:|---:|---:|
|OBJECT|−1.22|+2.71|+3.92 ± 5.36|+5.21|−1.28|2/3|
|GOAL|−1.22|+1.42|+2.64 ± 8.17|−0.21|+2.85|2/3|

The interaction describes how the mean effect of EX depends on the selected demonstrations. On OBJECT the same-batch combined arm remained 1.81 points below Random. On GOAL it exceeded Random by 1.22 points. The three-seed results support descriptive comparisons.

In the [density records](../debr_ex_diagnostics_20261227/density.csv), the lowest quartile by tenth-neighbor distance has a higher selection rate under RA than under K-Center by 4.87 and 5.01 percentage points. The mean radius falls from 0.5300 to 0.3233 on OBJECT and from 0.5708 to 0.3467 on GOAL relative to Random. The [fixed offline probes](../debr_ex_diagnostics_20261227/route.csv) show mixed changes in selected-component error after EX is added to RA, from 0.02786 to 0.03374 on OBJECT and from 0.04933 to 0.04811 on GOAL. A universal error reduction would exceed the evidence.
