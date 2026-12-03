# rlmi 原夹爪在通电闭合位的反馈

2026-12-03 北京时间 21:02:31.437 至 21:02:37.431，现场确认 rlmi 原夹爪已通电，两指合拢或只留很小缝隙。主机通过 usbmon 旁路监听现有桌面程序打开的 Pika USB 接口。此次未启动 ROS 驱动、未改变 CAN 接口状态、未发使能或设零命令。

| 读数 | 结果 |
| --- | --- |
| 完整电机对象 | 998 帧，末端另有一帧未收全 |
| 电压字段 | 998 帧均为 24.2 V |
| motor.Position 与 SDK 换算开度 | 998 帧均为 0.0205 rad，0.798840 mm |
| 电机转速与状态字 | 998 帧均为 0 rad/s、0x00（失能） |
| USB bulk OUT 提交 | 0 次 |
| USB 统计 | 11,992 个 USB 记录，内核报告丢包 0，未见传输完成错误 |

现场观察与本次近零读数相符。19:58 的同机静止采样中，现场也报告闭合，串口当时却回报 12.5 V、66.549232 mm。此次观测已足以排除“每次闭合都稳定偏到 66.55 mm”的解释。两段数据没有覆盖中间的状态变化，无法确定早先电压和开度字段为何不同。两次现场观察均无量具实测指距，静态样本也未验证中间行程的反馈连续性。[19:58 原始核对](../piper_pika_closed_reference_20261203/README.md)

rlmi 本轮两次系统盘点均显示 can0 处于 DOWN，第二次盘点只列出这一 CAN 接口。六轴使能位没有实时反馈可供核对。夹爪的 0x00 只描述夹爪驱动。

## 官方 ROS 速度参数

只读核对本地锁定版本的三处定义。`Gripper.msg` 的 `float64 velocity` 没有单位、非零初值或范围注释。新构造消息的数值为 0。单夹爪 launch 的 `mit_mode=true` 和 `ctrl_rate=50` 分别设置模式和控制回调频率，未传目标速度。驱动的速度缓存初值为 −1。回调遇到非零且与缓存不同的速度，将其转换为两个相同的 float 写入 0x0D，写入前没有速度限幅。0 会跳过速度写入。距离（0–0.098 m）和目标角（0–1.67 rad）有单独限幅。`mit_mode=false` 选用 0x17 位置命令。启动驱动时还会写入电流参数。三个文件均没有给出可用于 1.3.4 实机的速度上界。[消息定义](https://github.com/agilexrobotics/data_msgs/blob/868860123c40a0f7dc96984bb313fdc79afbaa8d/msg/Gripper.msg#L5) · [单夹爪启动文件](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/launch/open_single_gripper.launch#L10-L21) · [夹爪控制回调](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L480-L551)

本次物理微步、两档速度及往复验证均未执行（0/20 轮）。已有设备出现过意外向外运动，现场只有人工断能，且此次没有六轴状态反馈或已验证的独立限能工装，未取得 0x17 的实物控速结论。[之前的实际停机时序](../piper_b1_pika_root_cause_audit_20261202/disable_protocol_review.md)

本次原始抓包保存在本地，SHA-256 为 `8343068f4241de857520dadeb699f53f799329f7ea4f97699e0ac5fc3de762dc`。复算命令为 `python -B passive_status.py PATH_TO_PCAP`。[复算脚本](passive_status.py)
