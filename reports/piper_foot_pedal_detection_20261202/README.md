# USB 脚踏板识别记录

2026-12-02（北京时间），现场插入踏板后，Linux 于 14:05:32 为新设备 `KM-key08` 注册了 USB HID 键盘和鼠标接口。USB 厂商和产品标识为 `2704:2018`。

14:06:47 的 USB、输入设备及内核日志检查，与 14:07:11 的再次枚举一致。`/dev/input/by-id/usb-KM-key08_2018-event-kbd` 指向 `event15`，`/dev/input/by-id/usb-KM-key08_2018-if01-event-mouse` 指向 `event16`。

本次仅查询设备枚举和内核日志。踏板的实际按键映射和录制程序绑定尚待验证。
