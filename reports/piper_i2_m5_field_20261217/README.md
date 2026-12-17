# I2 M5 field review, 17 December 2026

Four executions starting between 16:45:43 and 16:50:30 (UTC+8), 1,862 executed predictions in 237 blocks. The 16:37:56 installation preview and 16:46:25 preview are excluded. The latter failed inverse kinematics on an eight-step target with no execution event. Its last valid preview showed J2 −11.74° and J3 +14.07°. The failing target was not archived, so its precise origin is unknown.

| Start | Elapsed | Result |
|---|---:|---|
| 16:45:43 | 11.51 s | Missed the handle twice. After the second miss opening resumed following the refresh. Operator ended the run. |
| 16:48:01 | 23 s | Opened drawer and transported the cube. Operator confirmed that the cube fell into the drawer after stop. |
| 16:49:24 | 4.90 s | Offset approach. Operator stopped before any close. |
| 16:50:30 | 23 s | Opened drawer and transported the cube. It was still held at the last frame. |

The four prior M4 and four current M5 records each showed two drawer openings and two cube transports, with no on-time release of either cube and no full task success. Recovery produced no handle capture in two M4 retries or one M5 retry. These are descriptive counts. The input views and operator stop times differ.

## Release, approach and recovery

Runs 2 and 4 both recorded one 55 mm position write plus a second identical write, with 5.96 and 5.41 s remaining at the refresh. Median current over the request interval remained around −1.04 A. In run 2 the high-rate tail crossed +0.3 mm just 22.95 ms before STOP and ended at 38.14 mm. The release after stop is insufficient evidence of a successful policy release or of a causal effect of disabling. Run 4 never crossed +0.3 mm. Handle release after a successful pull reached 50 mm within 1.27 s. After the second empty squeeze in run 1, the opening grew by a net 5 mm approximately 201 ms after the refresh. A completed host write does not establish device receipt. The current records cannot distinguish device command interpretation, controller state and mechanical loading.

Run 1 had a similar initial view mismatch to the previous M4 misses. Frozen replay changed the first target displacement from −8.75 to +4.50 mm along Y. The first eight steps still gave −0.46 mm actual displacement at the next observation. At the sample closest to 16 mm, first attempt and retry orientations differed from the training mean by 13.76 and 9.52 degrees. The vertical template residual at the close plan changed from 45 to 42 model pixels. This metric is an image-space proxy. A brief 5→55→5 pulse in runs 1 and 4 is retained in the writes list and grouped as one physical squeeze. Run 1 backed away 37.09 mm and lifted 24.70 mm after the first miss, then missed again.

In run 3 the wrist template correlation against seven nearby starts was only 0.511. External and wrist vertical offsets were −2 and +27 model pixels. The combined correction weight was 0.041. Independent wrist keypoints also indicate substantial displacement, with 13 of 27 feature matches consistent with the fitted transform. For the first four blocks raw Y was positive and processed Y negative. The measured Y displacement reached −24.59 mm after 1.2 s. Applying the directional interpolation at full blend in each individual frozen block produced positive Y in all four. This isolates a direction problem in the coupling to the visual weight. It does not establish closed-loop recovery.

Run 4 had two first-window discontinuities and isolated width readings of −17.06 and 0 mm. The second included an impossible current of 1,067,542,642 mA. Replacing only these two historical samples by neighbor interpolation changed the first affected block by up to 21.36 mm raw and 15.52 mm after local processing. No jaw decisions changed and the predicted arm difference during release was zero. A separate all-zero motor sample in the rolling tail at 21.22 s has no matching zero width at a policy query. A similar loaded release failure occurred without these outliers in run 2.

## Reproduction

Run `python -B review.py` locally. Other scripts require the private offline M5 directory on the Python search path, the console directory as the first argument, the original field archive, training reference data and, for model replay, the GPU environment. Summaries retain event indices, time, FK position, angle, width, aggregate motor statistics and hashes only. Five-number summaries use percentiles 0/10/50/90/100. Each write lists index, elapsed seconds, measured mm, goal mm, event type and host write delay in ms. The four run replays account for real offsets and resets. Variants start each block at the same recorded state and previous target. The M5 reference exactly follows the logged session schedule. The last run's first block had only one dispatched step, so the separate command metric at index 7 spans more than one block. Image review used the two archived views, with operator clarification for runs 2 and 3. No raw frames, recordings or model files are published. No station modifications or motion commands.
