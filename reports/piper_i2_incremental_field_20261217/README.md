# I2 incremental field review, 2026-12-17

Five windows were opened. Two ended with CAN errors before execution. Three entered execution, none reached block pickup. Times below are China Standard Time from the recorded start event. The second run ended with operator emergency stop or power-off per the operator. STOP acknowledgment was absent. An independent cause for the earlier preview errors has not been established.

| Start | Epoch | Observed failure | Termination |
|---|---|---|---|
| 22:27:02 | 1 | After closing, the arm continued inward and drifted laterally and upward. The finger gap grew under load and collapsed near the end. The images suggest lost contact. | Measured width range error, STOP acknowledged |
| 22:28:05 | 1 | Attempted withdrawal was dominated by sideways and downward predictions. No sustained drawer opening was visible. | Operator intervention, CAN error |
| 22:29:26 | 100 | Retreated before reaching the handle. Two brief close requests were reversed, measured gap stayed above 54 mm. | Operator ended execution |

Manual inspection used paired external and wrist images. The 20:51:14 M7 sequence visibly opens the drawer and was used for the pull reference. No raw images or demonstration sequences are included.

## Measurement

Nominal tip coordinates are in mm using the installed forward kinematics. Decreasing Y corresponds to withdrawal in these demonstrations. The median signed Y change over 45 frames from the first command below 50 mm was -111.84 mm in 50 training episodes. These coordinates do not directly measure rail travel, contact force or camera calibration.

Compare 30 consecutive predictions from 18 frames after the first 5 mm request. A negative Y increment counts as outward even if lateral or vertical motion is larger. Both raw and sent increments are relative to the image-time measured pose. Actual motion is the difference of endpoint feedback. In runs 1 and 2 and the M7 reference, respectively, 0, 25 and 30 of 30 raw predictions pointed outward. Actual Y changes were +4.9, +9.8 and -52.1 mm. Run 2 included one 66.6 ms prediction gap at 5.93 s, after the deviation started. A separate final rejected measurement is not recorded for run 1. The low raw prediction was mapped to 5 mm. It is not a measured limit violation.

Cross-replay uses the saved eight-pair windows and arm state histories under both deployed policies. Approach spans index 60 up to but excluding the first recorded close request. Each summary lists sample count, number of outward predictions, and mean XYZ increment in mm. The original policy exactly reproduced each of 496 logged predictions. On run 3, 54/66 epoch 100 predictions already pointed outward, versus 0/66 from epoch 1 on those same inputs. This is an open-loop comparison and cannot establish the outcome of another rollout.

Prioritize approach and contact-conditioned withdrawal direction in checkpoint evaluation. Compare matched holdout windows and archived field inputs before changing grip logic. Do not interpret these three interrupted runs as a measured success rate for a deployment population.

Run `python review.py` for a summary check. On the original private workspace, `audit.py` takes the console directory and `replay.py` takes the console directory followed by the three original execution logs in order. No live devices are used.
