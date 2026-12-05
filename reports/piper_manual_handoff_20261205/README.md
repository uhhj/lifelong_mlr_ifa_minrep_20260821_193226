# PiPER control handoff from the manual window

The manual UI previously held the CAN control lock for the lifetime of its window. The on-site manual processes were closed through their windows after passive confirmation of stationary feedback. The two observed handoffs added zero CAN transmit packets. The policy preview was left open.

The current manual window opens idle without taking the lock. The operator can take manual control and hand it to the strategy console from inside the window. Handoff closes the joint dialog and cancels its queued targets. The SDK transport rejects sends without manual ownership, and the controls that configure or move the arm require manual ownership. The existing STOP control remains available on a connected window.

A PyQt and PiPER SDK regression test used a private virtual CAN interface. It verified zero writes after handoff, a rejected SDK write and rejected manual retake while another process owned CAN, followed by reacquisition and angle sync without a command when reopening the joint dialog. An on-site idle window check confirmed that the new manual UI opened without locking CAN.

Installed on 2026-12-05 at 21:55:33 Asia/Shanghai. The existing strategy launch, current policy weights and STOP behavior were outside the edit.
