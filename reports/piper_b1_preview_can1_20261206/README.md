# B1 preview follow-up after the adapter moved to can1

All times are Beijing time. At 16:18:38 Linux enumerated device 107 at USB port 1-8.1.4 and gs_usb configured its interface. In the same second the kernel logged disconnection of the previous device instance at 1-8.1.1, after the new enumeration in log order. That ordering is consistent with the new interface receiving the next available name while can0 was still registered.

At 16:19:19 the only physical CAN interface was can1, index 284, in DOWN and STOPPED state. Its USB identity matched the existing STOP binding, which still referenced can0 at index 280. The existing read-only preview check queried can0 and failed because that interface was absent. The USB Wi-Fi adapter on a neighboring port also reenumerated. These logs do not establish a common cause.

The audit used only interface, binding, and kernel log queries. It did not change the interface name, bring up a CAN interface, or send any arm command.
