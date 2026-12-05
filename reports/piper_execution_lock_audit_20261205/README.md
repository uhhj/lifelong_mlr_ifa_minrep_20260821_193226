# PiPER confirmation rejected while manual control remained open

The 21:47:30.487 Asia/Shanghai rejection occurred after the operator confirmed execution and before a strategy start event. The manual control process still owned the shared CAN write lock. Both the manual main and joint windows were open.

The strategy stayed in preview and continued to produce complete predictions. The last observed pose and Pika opening were inside the selected profile's start range. A passive CAN sample showed all six axes enabled, J5 status 0x40 and no transmit packet increment during the sample.

The manual main window releases its write lock on exit. The strategy window can keep its preview open for a fresh on-site confirmation after handoff. This audit sent no control frames.
