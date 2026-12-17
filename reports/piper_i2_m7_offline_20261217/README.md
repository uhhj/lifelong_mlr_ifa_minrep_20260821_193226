# I2 M7 offline arm experiment · 2026-12-17

This is an exploratory offline result. The station and M6 files were read only. No robot executions were added. The 30 s setting and Pika USB 0x17 handle / cube / open targets of 5 / 30 / 55 mm remain in the offline manifest. No additional interlocks. The previous nine M6 outcomes are from the [field audit](../piper_i2_m6_field_20261217/).

## Training

The fixed 50 / 8 / 8 successful demonstrations yielded 6,287 / 904 / 995 post-release anchors with eight history frames and eight future actions after gap screening. Training uses wrist and external views from three history instants and arm history with running motion extrema. Four soft action heads cover lift, realignment, forward stroke and return. Sampling weights are 1 / 1.6 / 1.8 / 0.7. The displacement, orientation, progress and direction objectives are in policy.py. Both runs used the same seed, 128 samples per batch and 60 epochs with 3,000 updates each. Each passed two smoke batches.

The validation criterion selected future measured poses at epoch 13 (8.46 mm) over demonstration commands at epoch 3 (13.64 mm). The neural expert alone drifted in recursive replay, reaching negative nominal Z on three loaded records at gain 0.26. A second step fit six joint references with radial basis regression on the 50 training trajectories synchronized at release, lift apex, outside point, peak stroke and end.

The first blend used elapsed time. The reference alone scored 21.61 mm against 21.60 mm for that blend on eight synthetic test tails. It dominated the learned predictions. The candidate in candidate.json therefore uses a soft match to current pose and elapsed time. The validation sweep minimized the mean landmark error plus twice the local error on every fifth validation anchor. The selected mixture uses 40% neural action and 60% local reference displacement, with a 0.35 residual gain toward the matching pose. No future observation enters this match. These alternatives were investigated after inspecting earlier replays. The same test episodes and field logs were reused, so all results are exploratory.

| Fixed test anchors | 8-step mean mm | Angle error deg | Outside approach mm | Push mm | Forward sign |
|---|---:|---:|---:|---:|---:|
| M6 | 12.403 | 2.716 | 18.13 | 9.8 | 37/38 |
| cmd | 14.829 | 2.98 | 14.34 | 16.68 | 38/38 |
| meas | 9.021 | 2.033 | 12.61 | 7.35 | 38/38 |
| mixed | 34.405 | 7.109 | 32.43 | 40.26 | 30/38 |
| flow | 11.756 | 2.758 | 14.54 | 10.7 | 38/38 |

Common anchors are 125 points on a stride-eight grid. Position is nominal forward kinematics. Angle is the norm of relative rotation-vector residuals. The 38 forward examples have a final ground-truth Y increment over 4 mm. The raw neural heads are evaluated before inverse kinematics and handoff. Mixed and flow include the inverse solution and opening handoff. Flow reduces the eight-test-tail landmark score from 44.04 to 27.89 mm versus the unregularized measured expert. It sacrifices local accuracy, particularly on push. This score averages the two 3D landmark errors plus absolute height-extrema errors. Synthetic tails use measured initial motion, unsigned jaw gaps in the arm-only dispatcher and a fixed 30 Hz schedule.

## Nine archived M6 runs

M6 predictions were recomputed for all 5,506 dispatches. All gripper targets match. At the first 30 to 55 mm edge the arm expert blends in according to measured jaw opening at replans. Earlier arm targets and all jaw outputs are preserved. Release is a command event and cannot confirm cube placement. The empty grasp on run 7 also invokes the new arm behavior. Runs 1, 4 and 8 have no handoff. The first three logs had a 23 s budget. Replays never append missing frames.

| Run | M6 observation | Measured arm stroke mm | M6 replay mm | M7 flow replay mm |
|---|---|---:|---:|---:|
| 1 | missed_handle | – | – | – |
| 2 | partial | 111.7 | 102.78 | 153.19 |
| 3 | near_closed_gap | 115.8 | 102.84 | 161.12 |
| 4 | approach_ended | – | – | – |
| 5 | no_effective_push | 6.7 | 8.54 | 136.55 |
| 6 | partial_then_j5 | 89.1 | 68.56 | 152.95 |
| 7 | empty_grasp | – | 0.21 | 155.82 |
| 8 | closed_at_handle | – | – | – |
| 9 | small_push | 26.4 | 13.62 | 106.58 |

Only 2, 3, 5, 6 and 9 had the cube inside. At gain 0.26 their median stroke grows from 68.56 to 152.95 mm against a successful training median of 177.69 mm. Flow advances on 304/305 steps of the maximum-rise intervals. Run 9 falls short at 106.58 mm and ends its stroke high. The inferred stroke is the largest later increase in arm Y. It includes free travel. Archived pixels, opening, timings and replan indices remain fixed while arm feedback follows a first-order update. Gain 0.4 is a sensitivity check. Neither case simulates contact, friction, object motion, visual feedback from the changed path or actual closure.

With original feedback and previous dispatch restored at every step, the realignment sign after native dispatch improves from 137 to 192 of 203. Positive push steps drop from 279 to 133 of 624, including 149 to 7 of 251 in run 9. This proxy includes time spent returning or stalled and counts highly correlated steps. The recursive result cannot establish robust recovery on the recorded off-path states. There is no M7 hardware success rate.

## Evidence and reproduction

Run python -B review.py for the public arithmetic checks. In evidence.json, paired tuples contain sample count, correct raw sign and correct dispatched sign. Lift and outside approach use 0 to 0.65 s and 0.65 to 2 s after measured opening reaches 50 mm. Push uses samples from 1.5 s with nominal Y below 160 and Z below 105 mm. Simulation tuples contain stroke, minimum nominal Z, peak Y, maximum raw J5 degrees and pre-existing guard events. A missing entry means no handoff. All diagnostic windows are for analysis only.

Private reproduction requires the original inputs.py helpers, station modules, data, weights, phase marks and archives on rlmi. Run each script with the station root and helper directory as arguments in a separate offline directory. Order is preflight, features, policy, held, field_cache, baseline7, paired7, simulate, regular, audit7, ablation7, flow7, anchor_flow, collect7. Regenerated checkpoint hashes must be recorded locally for a new run. The public folder contains no model payloads, camera frames, demonstrations or raw logs.
