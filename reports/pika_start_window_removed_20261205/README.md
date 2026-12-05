# Remove the extra Pika startup opening window

The physical B1 profile had two extra startup checks centered on the 66 mm release target. The USB adapter applied ±0.65 mm and the binary state machine applied ±1 mm, including during virtual preview. Both absolute startup checks were removed. The gripper still initializes the binary state as open and sends no positioning command to force the opening to 66 mm at startup.

The existing B1 profile start range remains 64–68 mm. Fresh, stationary and disabled feedback is still required. Relative motion monitoring during enable, the binary 41 and 66 mm targets, reverse-response handling and STOP are unchanged.

Offline acceptance covered 64.00, 65.24, 66.27, 67.26 and 68.00 mm. Enabled, moving, stale, invalid and faulted samples were rejected. The test intercepted all writes and verified that starting sent no position packet. Installed on 2026-12-05 at 22:02:40 Asia/Shanghai. No policy guard was running at installation.
