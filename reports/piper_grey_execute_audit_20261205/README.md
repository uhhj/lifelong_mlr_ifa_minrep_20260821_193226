# PiPER physical-gripper preflight disables execute

At 21:58:53 Asia/Shanghai, the active strategy window displayed a Pika USB opening of 65.24 mm. The physical 0x17 profile requires an initial opening from 65.35 to 66.65 mm, with recent stationary disabled feedback. The window disabled “execute one round” at this check. Its table's 64–68 mm range describes demonstrations.

Six-axis feedback showed no active drive fault, and preview predictions were still being delivered. The manual UI had released the CAN control lock at the first check. A second strategy window retained the end status of the earlier session and had no active preview. This audit read the running windows, policy logs, and passive CAN feedback.

After the opening was adjusted, the 21:59:06 confirmation started a run at 66.27 mm. At 21:59:16 the 0x17 guard reported a reverse response, the arm acknowledged STOP, and the Pika disabled acknowledgement was recorded. The button then returned to its disabled state with the preview session ended. A passive status sample at 21:59:41 still reported arm STOP. All six drive status bytes retained their enable indication, so STOP should not be described as six-axis power removal.
