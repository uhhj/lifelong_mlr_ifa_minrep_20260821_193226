# PiPER manual control alongside strategy preview

Both launchers previously took the same exclusive CAN lock at GUI startup. The strategy preview guard also held it, even though the SDK connection does not send arm commands during preview.

The strategy desktop now opens without the control lock. The guard acquires the CAN and teleoperation control locks after on-site execution confirmation and before any motion initialization. A rejected start leaves the preview running and releases any lock acquired by that attempt. An active run keeps both locks through STOP, its acknowledgement, and actuator cleanup. The manual UI retains its existing lock and the independent STOP is unaffected.

The offline launcher tests permit both window-opening orders and reject the legacy guard. The offline guard tests exercise manual and teleoperation lock contention, cancellation, release and retry, STOP, a conflicting control source and the 500 ms watchdog. Simulated CAN and serial transports were used for the motion paths. Preview and cancellation produced no control frames.

Installed on 2026-12-05 at 21:41:55 Asia/Shanghai. The existing manual UI and joint window remained open while the corrected strategy desktop was reopened. A live passive B1 preview returned joint feedback twice and exited with zero execution events while the manual UI kept the CAN lock. The measured pose was outside the selected weight's start range, so this check returned angles without model targets. Live motion was not tested.
