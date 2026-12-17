# PiPER I2 · first incremental stage from the three-task E10 model

Completed 2026-12-17 on rlmi. The starting point was the [E10 recommendation from 20 candidates](../piper_mlr_ifa_val24_20models_20261216/). The M7 hardware success prompted this experiment. That ODE model, field recordings and controller logic are independent of the incremental run. No policy was deployed.

## Protocol

- Followed the [repository's state-enabled MLR+IFA protocol](../goal_seed42_state_v2/run/protocol_audit.md) for the first incremental task. B1, I1 and B3 are pretraining tasks. The incremental memory starts empty. The similarity routine saw I2 alone, selected no old pair, and returned zero IFA loss throughout. There is no measurement of the benefit of IFA at this stage.
- The PiPER adaptation uses the original E10 action units, state in radians/metres, both camera views, the new language prompt, and the prior gap and gripper-validity masks. It uses the first ten training episodes in cached order (all from the first collection batch), 4,567 windows, 167 masked jaw labels, 457 updates per epoch, 100 epochs and seed 42. The last batch has seven examples. Old-task training features were not supplied to the formal trainer. At completion a seeded index into the private frozen I2 cache retained 2,284 windows for replay.
- A preliminary run used all 50 training demonstrations and preloaded half the old training windows. It was stopped after epoch 20 when the requested original protocol was clarified. Its checkpoints, optimizer and results were excluded from the formal run. Shared frozen inputs were exported from E10 before that trial. The independent training directory contains only the I2 training cache and the four validation caches. Selection for gradients is restricted to the ten episodes. No test examples were used for model selection.
- The PiPER port uses compact frame-indexed frozen features, two CUDA graphs for full and short batches, FP32 incremental optimization, the original BF16 E10 feature path and the same BF16 temporal decoder for all validation passes. Only the six-layer GPT decoder and five-mode GMM head were updated. The first temporal token of the last frame is the readout. AdamW, peak learning rate 0.0001, 500 update warmup, linear decay, gradient norm clipping at 100. Model snapshots reference the frozen front end by hash.
- No early stopping. The final epoch is the protocol checkpoint. The best validation NLL checkpoint is an additional diagnostic. Temporal losses and metrics are computed over overlapping windows. Comparisons on the selection set do not estimate physical success.

## Recomputed validation

Each task has eight held demonstrations. Error is mean absolute joint error across six axes. The most probable mixture component supplies the predicted target. Jaw agreement uses the historical 50 mm split on valid targets. Switches require adjacent valid rows. Matching preserves event order and direction within 500 ms. The hit column counts the subset within 200 ms. Extra counts unmatched predictions. SD is the mean predicted marginal standard deviation of the six arm actions.

| Model | Task | NLL | Error (deg) | Jaw agreement (%) | Hit / true | Extra | SD (deg) |
|---|---|---:|---:|---:|---:|---:|---:|
| E10 | B1 | -8.858 | 0.483 | 95.65 | 13/16 | 1 | 0.567 |
| E10 | I1 | -8.801 | 0.481 | 97.02 | 14/16 | 0 | 0.560 |
| E10 | B3 | -5.919 | 0.595 | 88.73 | 10/15 | 8 | 0.551 |
| E10 | I2 | 7.780 | 1.187 | 90.50 | 26/40 | 5 | 0.696 |
| I2 epoch 1 | B1 | -3.494 | 0.787 | 93.58 | 12/16 | 6 | 0.640 |
| I2 epoch 1 | I1 | -4.797 | 0.683 | 97.31 | 15/16 | 0 | 0.644 |
| I2 epoch 1 | B3 | -4.768 | 0.685 | 86.40 | 8/15 | 9 | 0.765 |
| I2 epoch 1 | I2 | -2.664 | 0.936 | 91.95 | 33/40 | 8 | 0.783 |
| I2 epoch 100 | B1 | 383.423 | 1.030 | 88.85 | 12/16 | 19 | 0.202 |
| I2 epoch 100 | I1 | 262.522 | 0.951 | 95.71 | 13/16 | 0 | 0.217 |
| I2 epoch 100 | B3 | 251.701 | 0.864 | 79.85 | 6/15 | 11 | 0.231 |
| I2 epoch 100 | I2 | 410.822 | 0.874 | 92.25 | 34/40 | 7 | 0.237 |

The final model reduces I2 point error relative to E10, but validation NLL rises sharply after the earliest epochs and all three base tasks lose arm accuracy. The training objective alone is unsuitable for selecting the deployment checkpoint. The paper-aligned final artifact and the early candidate are both retained privately.

## Reproduction and audit

Run python -B review.py for the public arithmetic checks. The curve columns in evidence.json are epoch, updates, raw IFA, training loss, I2 validation NLL, I2 joint MAE and I2 jaw agreement. The private workflow uses registry.py and encode.py with the [pretraining adapter](../piper_mlr_ifa_pretraining_100_20261216/source/), followed by adapt.py, train.py, audit.py 100, finish.py and switches.py. The post-run checks read back the optimizer, verify finite weights and learning-rate steps, reload all three evaluated models and compare the saved metrics. The repository contains no checkpoints, images, feature payloads or recording contents.

## Separate recorder update

I3 now reads “从中间盘子夹起杯子，放入右边盘子”. Only the I3 description changed in the active recorder. The task identifier, other tasks and prior recordings were preserved. The open recorder was closed normally and its original launcher restarted. A withdrawn selector verified the new option. The launch default remains B1. No recording or motion was initiated by this update. The patch, update utility and lightweight verification are included separately from the training results.
