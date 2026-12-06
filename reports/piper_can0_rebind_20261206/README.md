# PiPER USB-CAN rebind on December 6, 2026

At 16:32 Beijing time the USB adapter was verified against the existing STOP binding, configured as can0 at 1 Mbit/s in transmit-capable mode, and brought UP. The STOP binding was refreshed from interface index 280 to 286. The STOP and preview binding checks both passed. The controller remained in Linux CAN ERROR-ACTIVE state during verification.

Passive capture received all three six-axis joint feedback IDs and all six drive feedback IDs. No bus errors, bus-off events, receive drops or transmitted frames were reported by the interface during the follow-up check.

The preview waiting at the time of the rebind reported one SDK receiver queue drop and exited. A subsequent read-only retry with both actuation methods blocked held for 12 seconds, received synchronized feedback, and exited cleanly. The current start pose remains outside the selected policy's demonstrated range. No STOP, enable, reset or motion instruction was sent.
