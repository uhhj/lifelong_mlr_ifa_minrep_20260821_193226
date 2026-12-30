# Gated rollout BC compared with DEBR

We evaluated a gated action-cloning control on LIBERO-GOAL and LIBERO-OBJECT. The control uses the sampled action sent to the simulator on each successful history window. Its retention term and historical gate probe both use mixture negative log likelihood. The reference is the archived full DEBR policy with distributional targets and its corresponding probe. Both methods use the same gate conditions and the same collection budget. Each follows its own policy during training, so the collected trajectories and the occupied history slots can differ.

## Results

Entries give the mean and sample standard deviation across seeds 41, 42 and 43. The difference row reports paired DEBR minus control differences computed before rounding. All scores except NBT use percentages. NBT and all mean differences use percentage points. Lower NBT and higher success scores are better.

| Suite | Method | FWT | NBT | AUC | OldFinal | NewFinal | FinalAll |
|---|---|---:|---:|---:|---:|---:|---:|
| GOAL | CADL + Rollout BC + Gating | 83.33 ± 2.89 | -0.93 ± 2.51 | 83.96 ± 2.97 | 82.22 ± 2.55 | 85.00 ± 5.00 | 82.92 ± 2.89 |
| GOAL | DEBR (archived) | 89.58 ± 1.91 | 5.28 ± 5.20 | 87.26 ± 2.65 | 83.89 ± 2.55 | 88.33 ± 7.64 | 85.00 ± 2.50 |
| GOAL | Paired difference | 6.25 ± 3.75 | 6.20 ± 3.67 | 3.30 ± 5.42 | 1.67 ± 5.00 | 3.33 ± 2.89 | 2.08 ± 3.82 |
| OBJECT | CADL + Rollout BC + Gating | 74.58 ± 13.01 | -6.94 ± 11.18 | 79.17 ± 12.15 | 78.89 ± 9.62 | 73.33 ± 37.53 | 77.50 ± 14.42 |
| OBJECT | DEBR (archived) | 80.42 ± 8.51 | -11.02 ± 11.57 | 86.49 ± 2.19 | 81.11 ± 6.74 | 96.67 ± 5.77 | 85.00 ± 4.51 |
| OBJECT | Paired difference | 5.83 ± 11.27 | -4.07 ± 2.26 | 7.33 ± 12.57 | 2.22 ± 8.55 | 23.33 ± 40.72 | 7.50 ± 16.54 |

## Paired AUC by seed

| Suite | Seed | Gated rollout BC | DEBR | Difference |
|---|---:|---:|---:|---:|
| GOAL | 41 | 84.062 | 85.625 | +1.562 |
| GOAL | 42 | 80.938 | 90.312 | +9.375 |
| GOAL | 43 | 86.875 | 85.833 | -1.042 |
| OBJECT | 41 | 65.312 | 86.354 | +21.042 |
| OBJECT | 42 | 88.021 | 84.375 | -3.646 |
| OBJECT | 43 | 84.167 | 88.750 | +4.583 |

## Interpretation

On GOAL, the paired mean AUC difference was +3.30 points. DEBR had higher AUC in 2 of the three seeds. The mean differences in final old-task and all-task success were +1.67 and +2.08 points. The NBT difference was +6.20 points.

On OBJECT, the paired mean AUC difference was +7.33 points. DEBR had higher AUC in 2 of the three seeds. The mean differences in final old-task and all-task success were +2.22 and +7.50 points. The NBT difference was -4.07 points.

## What drives the AUC differences?

Each entry below is the difference in success rates averaged over the stages in which the indicated task was evaluated, divided by four. These contributions sum to the AUC difference before rounding.

| Suite | Task 6 | Task 7 | Task 8 | Task 9 | Total |
|---|---:|---:|---:|---:|---:|
| GOAL | -0.938 | -0.556 | +3.958 | +0.833 | +3.299 |
| OBJECT | -1.354 | +1.389 | +1.458 | +5.833 | +7.326 |

Task 8 accounts for the largest GOAL gain. At acquisition, DEBR succeeded in 56 of 60 episodes and the control in 44. At the final stage these counts were 50 and 43. On OBJECT, the final task accounts for 5.83 of the 7.33 AUC points. For seed 41 on that task, DEBR completed 20 of 20 episodes and the control completed 6. For seeds 42 and 43 together, the methods each completed 38 of 40. The average AUC advantage on OBJECT therefore depends strongly on one seed.

The three seeds in each suite give descriptive comparisons. DEBR has lower NBT on OBJECT and higher NBT on GOAL. Final old-task success and the change from acquisition measure different aspects of retention.

Archived DEBR and the new control used matched initial conditions and noise. The control reproduced all six same-machine CADL Task 6 checkpoints at the parameter level. The archived DEBR runs were trained separately. At Task 6 acquisition the success counts were 47 versus 45 on GOAL and 30 versus 32 on OBJECT (DEBR versus control, 60 episodes each). Those initial cells contribute +0.21 and −0.21 points directly to the respective AUC differences. This arithmetic decomposition does not isolate the downstream effect of the different initial policies.

The comparison estimates the joint effect of the retention target and its matching historical probe under the same rule for accepting an update. The independent unit for the paired summary is a training seed. The 200 episodes for each run measure the performance of the same policy sequence.

## Metrics and execution checks

Each run used four stages, Tasks 6 through 9. We measured success on each seen task over 20 evaluation initial states at every stage. FWT averages the four acquisition success rates. NBT averages the acquisition drop over later stages within each task, then over the first three tasks. AUC averages the success rates from acquisition onward within each task, then gives all four tasks equal weight. OldFinal, NewFinal and FinalAll are the final-stage means over Tasks 6–8, Task 9 and Tasks 6–9, respectively.

The six runs completed 2,400 epochs, 544,800 committed updates and 1,012,500 production optimizer calls. The 546 isolated admission calls were counted separately. The server and an independent local audit checked all 47,400 gate decisions. Training used 240 collection attempts on initial indices 20–29. The 1,200 formal evaluation episodes used indices 0–19 and matched the DEBR reference by stage, task, initial-state hashes, environment seed and noise stream.

The initial GOAL run began under a serial dispatcher. The other two lanes joined it for concurrent training. At stage boundaries, the staged lanes released resources for one simulator group at a time. The two remaining GOAL lanes also yielded at committed epochs before the first lane entered each subsequent simulation. Full-state restore checks covered model parameters, gradients, optimizer, schedule, training modes, random number generators and the update cursor. The first dispatcher honored the handover signal after its training process returned zero. The replacement completed evaluation, reconstruction and final verification. OBJECT ran three staged lanes concurrently. The recorded 24 collection intervals and 120 evaluation intervals do not overlap.

## Reproduction from the lightweight evidence

Run `python -B compare_episodes.py` from this directory to check the paired episode ledger and recompute both suite summaries. The companion files `per_seed.csv`, `cells.csv`, `stage_budget.csv`, `case_audits.csv`, `restores.csv` and `simulator_order.csv` give the individual metrics and execution checks. The `execution` directory contains the scheduling code used alongside the frozen implementation in the parent directory. The archived training data and models remain private.
