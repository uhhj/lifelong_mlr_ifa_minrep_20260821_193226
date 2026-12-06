# Follow-up after the B1 USB-CAN adapter reappeared

All times are Beijing time. Linux enumerated the adapter on the old USB port at 16:15:15, recorded a disconnect at 16:15:44, and enumerated it on another USB port at 16:15:47. The earlier 16:09:21 disconnect was confined to the adapter in the matching kernel messages. The current logs establish enumeration and port changes, without identifying why the adapter was disconnected.

The read-only preview failed at 16:15:54 during the interface readiness check. At 16:17, gs_usb had registered can0. The interface was DOWN and its CAN state was STOPPED. The USB identity matched the existing STOP binding, the interface index changed from 280 to 283, and the host boot identity matched. Starting the adapter with the expected 1 Mbit/s configuration and refreshing the binding for transmit-capable operation remain separate from restoring USB enumeration. No interface or robot state was changed in this audit.
