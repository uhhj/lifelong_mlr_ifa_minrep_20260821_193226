# I2 M5 console, 17 December 2026

Installed as an additional I2 ODE profile. All prior profiles are identical, including M4. The unchanged J35/E03 and M4 weights feed the M5 wrist correction. The station uses the same bank fingerprint as in offline replay. The runner forwards the correction weight to the six-axis target calculation and reuses the original joint bounds and tracking checks. Pika USB 0x17 uses 5 mm closed and 55 mm open. The existing M4 and new M5 timer both ended at 23 seconds under a simulated clock.

The replayed feedback observer preserves the first edge. On fresh feedback showing less than 1 mm progress toward an open goal after 1.40 s, it requests one identical open packet. It never repeats a closing command. No added start or motion gate. This is the previously reviewed offline behavior. The effectiveness of the extra packet under load is unmeasured.

## Evidence

The staged console ran GPU inference on all 2,006 steps in 253 blocks across four field records. Mock arm and gripper methods exercised the actual session handler without devices. Maximum discrepancy from the offline adapter stayed below 4e−9 rad. First-block Y displacements in mm were +17.07, +4.79, +4.85, +8.14. Extra open events occurred only in runs 1 and 4. Eight held-out demonstrations supplied 424 additional blocks, with finite targets and both jaw states in each run.

The live read-only probe returned 361 complete eight-frame windows and 47 M5 replans with zero missing state windows. CAN transmit counter change, USB position writes and executions were all zero. It ended as a preview. Only the idle station window was reopened with M5 selected. The separate manual UI and Joint Control remained open.

Execution readiness was false. The observed status 0001010001000000 encodes standby and emergency stop in the installed PiPER SDK. Replaying the last observed pose through the pre-existing joint check separately reported J2 at −1.11 degrees outside its tolerance. No device configuration, mode, enable or reset changes were requested. This verifies installation and prediction only. Physical release and grasp recovery remain untested.

Run `python -B review.py` for the lightweight evidence check. Staging and replay scripts require the private experiment directory and station software. No device recordings, camera frames, weights or reference bank are included.
