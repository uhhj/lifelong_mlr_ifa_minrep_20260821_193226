# B1 read-only preview startup failure on December 6, 2026

All times are Beijing time.

- At 16:09:21 Linux logged a USB disconnect for device 102. The preceding enumeration identified device 102 as the candleLight USB-to-CAN adapter handled by gs_usb. The previous preview stopped updating in the same second.
- Between 16:11:47 and 16:11:48 repeated read-only preview launches exited in the existing CAN connection check. The helper failed when it queried can0. This check runs before starting camera capture and model inference.
- At the time of inspection Linux listed no CAN interface or candleLight USB device. The RealSense D435i and D405 video nodes were still present.

The host lost the adapter at the USB level. The logs do not determine whether it was physically unplugged or the cable, port or hub dropped the connection. No interface, STOP binding or hardware state was changed during this audit.
