# I2 M4 field audit, 17 December 2026

Four executions, 2,006 decisions. Times are local (UTC+8). The 15:40:11 preview is excluded. Pika USB 0x17, 5/55 mm, 23 seconds. All four runs ended with STOP feedback. No policy, station, actuator or calibration changes. Outcomes are limited to the recorded interval.

| Start | Result from two camera views and feedback | Stop |
|---|---|---|
| 15:45:35 | Drawer opened, cube lifted and transported, cube retained | 23 s |
| 15:47:12 | Empty handle grasp, then two more misses | Operator at 14.37 s |
| 15:48:16 | Empty handle grasp, reopened and withdrew before next close | Operator at 6.67 s |
| 15:49:23 | Drawer opened, cube lifted and transported, cube retained | 23 s |

## Release

At 15.706 and 15.517 seconds into runs 1 and 4, the target switched to 55 mm. The M4 target stayed open for 218 and 224 steps (7.294 and 7.473 s) with zero reversals. The M3 shadow on these same observations had maximum open spans of 0.657 and 0.690 s and 8 and 2 reversals. This comparison describes decisions conditional on M4 inputs. Separate M3 trajectories could differ.

The host recorded one completed USB write per switch, with no new write for an unchanged target. Width stayed within 37.68–37.74 and 38.20–38.23 mm across 218 and 224 distinct feedback stamps. Median current stayed near −1043 mA across both switches. The earlier handle releases reached 50 mm in about 1.30 s with one write each. Host write completion does not establish device acceptance. These records cannot separate command reception, motor control and loaded mechanics. Longer open intent alone did not release either cube. Investigate device-side target uptake and motor response under different loads.

## Recovery

All four empty grasps were followed by opening to 50 mm within 0.62 s, backing away 22–29 mm along Y and gaining 21–34 mm in Z (separate extrema). The shadow would have commanded eight close steps during each reopening. Only two retries were executed, both in run 2. Their measured FK positions at close differed by about 0.5 mm. At the closest sampled width to 16 mm, their orientations differed from run 1 by 28.79° and 32.93°. Neither grasp held the handle. Review visual handle-to-finger offsets and orientation in addition to Cartesian position on the return path.

## Approach

Initial joint readings differed from run 1 by less than 0.1° per axis. Wrist handle template matches were 95 and 96 px lower in runs 2 and 3 at 640×480, also 28 px lower on every initial model frame at 192×144. External landmarks moved at most 1 px per axis. These observations do not identify a physical cause.

| Run | Raw endpoint delta Y | Processed delta Y | Measured at next query | Processed after wrist swap |
|---|---:|---:|---:|---:|
| 1 | 22.41 | 17.07 | 12.31 | Synthetic tracking fault |
| 2 | 19.92 | −11.21 | −6.45 | 19.08 |
| 3 | 19.88 | −11.15 | −6.69 | 20.74 |
| 4 | 20.96 | 8.14 | 1.76 | −6.81 |

All displacements in mm from the initial observed pose. The first eight predictions and processed targets reproduced the logs within 1e−5. Per-axis processing changed joint proportions, reversing endpoint Y for runs 2 and 3. Test coordinated scaling offline within existing bounds. Swaps keep original feedback and timings, using run 1 for runs 2–3 and run 2 for runs 1 and 4. Changing only the external camera, width or shifting the wrist image up 30 px did not restore positive Y in runs 2–3. A synthetic fault is specific to frozen-feedback replay. It did not occur in the field. No closed-loop success rate can be inferred.

## Evidence

Run `python -B review.py` on the lightweight event summaries. The other analysis scripts take the station code directory as the first argument and require the private archived inputs, local dependencies and for first_block.py the deployed model. Raw logs, images, weights and training data are excluded. Times in seconds, poses in mm, angles in degrees, current in mA. Five-number summaries use percentiles 0/10/50/90/100. Write events list index, time, observed width, FK XYZ, current, target and host delay in ms. Motor history is a rolling tail. The evidence retains selected event summaries, file hashes, normalized stop categories and first-block comparisons. Frame reviews were manual.