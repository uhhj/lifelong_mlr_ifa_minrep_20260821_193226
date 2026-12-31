# GPU memory and elapsed time for completed LIBERO runs

Device memory refers to the GPU-wide used-memory reading from nvidia-smi. The largest observed value is a lower bound on the peak for that workload. A sparse reading cannot establish a whole-run peak. All times below exclude formal evaluation and pretraining.

## Measured memory

|Workload|Concurrent training runs|OBJECT, highest sampled MiB (GiB)|GOAL, highest sampled MiB (GiB)|
|---|---:|---:|---:|
|DEBR, main order, Task 8 of seed 42|1|2,124 (2.07)|Unavailable for this profile|
|DEBR, reverse order|2|4,199 (4.10)|4,159 (4.06)|
|CADL + Rollout BC + Gating, main order|3|6,240 (6.09)|6,352 (6.20)|
|DEBR, reverse order, formal simulation|0|7,621 (7.44)|7,580 (7.40)|
|CADL + Rollout BC + Gating, formal simulation|0|7,812 (7.63)|7,664 (7.48)|

The [main profile](../debr_training_costs_20261231/REPORT.md) includes 60 readings over 118.126 seconds. A separate query of the same worker shortly before the profile showed 2,108 MiB for the training process and 2,124 MiB on the device. The incremental policy had 21,633,611 parameters. The [training loop](../support_gate_full_s_object_20261028/seed42/train.py#L90-L97) evaluates candidates sequentially on the same policy and [captures state on the CPU](../support_gate_full_s_object_20261028/seed42/runtime.py#L70-L76).

The two-run reverse-order samples match two distinct DEBR workers in training without an environment lock holder. There are five such OBJECT samples and two GOAL samples. Three additional readings were taken during DEBR formal evaluation. The controller also ran mixed baseline and DEBR pairs, excluded from these device summaries. A separate OBJECT sensitivity test at retention weight 0.05 reached 6,051 MiB for two workers in a 30-sample window. It uses a different configuration.

The [three-seed control](../gated_rollout_bc_20261229/final/REPORT.md) used archived DEBR as its comparator. At the highest of seven OBJECT training snapshots the three control processes used 2,036, 2,076 and 2,036 MiB. At the highest of fourteen GOAL training snapshots they used 2,120, 2,070 and 2,070 MiB. The device readings include other GPU allocations. We matched all three live process identifiers and their training intervals. Six separate snapshots cover active formal evaluations of the control. These observations do not measure three concurrent full DEBR runs.

## Elapsed training time

|Schedule|OBJECT|GOAL|
|---|---:|---:|
|Main DEBR, one seed at a time, hours per seed|7.71 ± 1.71|4.30 ± 0.10|
|Reverse DEBR, two available slots, hours per seed|6.18 ± 0.73|5.03 ± 0.19|
|Reverse DEBR, elapsed span across all three seeds, hours|12.39|10.80|
|Gated Rollout BC, up to three workers, elapsed span across all three seeds, hours|10.30|8.67|

Per-seed statistics use the sample standard deviation across 41, 42 and 43. The main timing uses the serial job boundaries described in the main profile. Reverse timing runs from dispatch to successful training exit, including collection and any scheduling waits. Group spans cover the first start to the last completion, including staggered starts, competition and any intervening gaps. The control spans use the first Task 6 admission file to the last Task 9 collection exit. These timings have different boundaries and training conditions. Main and reverse DEBR respectively used 195,300 and 191,000 optimizer calls on OBJECT and 142,200 and 161,700 on GOAL. No parallel speedup is inferred.

Run `python check.py` to recompute the summary from [scalar observations](observations.json) and previously accepted archives. In the original workspace `python check.py --local` also reconstructs the scalar records from their archived sources. No training, rollouts or policy changes were made.
