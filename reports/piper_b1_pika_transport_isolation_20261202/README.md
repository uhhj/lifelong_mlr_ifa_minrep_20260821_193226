# Pika 异常张开的定位与监听修复

本次修复了 rlmi 对本机 CAN 下行的监听盲点。夹爪的异常驱动仍未修复。现场目前只有腕部线，独立供电及腕部信号是否连通尚未证实。本次未改执行台、权重、STOP、限位、夹爪模式或固件，未远程使能或驱动设备。

## 三次异常之前写了什么

从独立 USB 上行读到设备标识 `Pika_Gripper` 和版本 `1.3.4`。使用三轮记录中 STOP 前 55 ms 内首个反馈相电流超过 +500 mA 的时刻作比较基准，该阈值仅用于离线对时。向前找最近一次 USB 位置提交，分别相隔 12.714、14.217、17.937 ms。三条的角度字段均未含 CR、LF、XON 或 XOFF 字节。第三轮同一角度的完全相同负载在 213.515 ms 前已经出现，第一次发送后 20 ms 内的最大反馈速度仅为 0.011 rad/s。仅凭某个特殊角度或其编码无法解释这三次异常。板内收到及采纳的角度仍不可见。[复算数据](evidence.json) · [三次实际 USB 目标和电机响应](../piper_b1_pika_reverse_20261202/README.md)

现场与官方 Python SDK 均以位置指令 22 发送角度。官方 ROS 驱动另有位置速度模式 23，也有电流和速度设置。公开源码没有给出与此台板卡的固件兼容表，也没有说明切换模式可以消除这种异常，因此没有在带电设备上试指令或设置新电流。[官方 Python SDK](https://github.com/agilexrobotics/pika_sdk/blob/master/pika/gripper.py) · [官方 ROS 协议定义与调用](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp)

## 本机 CAN 下行的可见性

现场 SDK 在 `hardware_port/can_encapsulation_v0_4_0.py` 第 158 行建立发送 socket 时设了 `local_loopback=False`。旧记录使用 SocketCAN 接收，三轮都收到从臂状态变化，却没看到本机主动发出的 STOP 帧。其他同样关闭发送回显的本机程序也可能漏记。旧记录中未看到 0x159，不能据此排除这些程序的夹爪命令。这是取证范围的限制，尚无证据证明当时确实有第二个发送者。

rlmi 原有 `~/.local/bin/pika-evidence` 入口增加了 `can-usb.pcap`。根据 can0 的 sysfs 绑定识别 gs_usb 接口、总线、USB 地址和批量端点。分别记录适配器的所有主机下行及完成状态，以及返回端点中的 0x150、0x159 和用于对时的 0x2A1。原有 Pika USB 数据和 SocketCAN 文件仍分别保存。设备身份或通道变化时会结束当前记录。安装版本 SHA-256 为 `49e5d912e48c9b036a72d7d731b8da05fe481f84c320c75275fd48a076cac344`。[记录程序](capture_pair.py) · [Linux gs_usb 驱动的帧格式](https://github.com/torvalds/linux/blob/master/drivers/net/can/usb/gs_usb.c)

8 秒的静止被动检查收到 1,599 条 USB-CAN 状态帧，每条在 1 ms 内都能找到相同负载的 CAN 状态帧，匹配时间差中位数为 0.009 ms。内核记录的抓包丢失为零。当时没有 USB-CAN 下行，Pika 串口也没有流量，采集器明确标出了 Pika 的空记录。另用 10 种文件内构造的 USB 记录核验过滤器，并离线区分本机 0x159 提交、适配器回显、总线上收到的 0x159 和本机 STOP；没有发送这些测试帧。[复算程序](audit.py)

对有三路记录的新会话，可在保存数据的主机执行 `python3 -B audit.py --window <采集目录> <执行会话目录>`。输出单列时间覆盖、内核丢包、是否看见预期的本机 STOP 以及各类控制帧数量。三轮旧记录不含适配器下行归档，复算会明确报告这项缺失。USB-CAN 适配器也无法直接观察 PiPER 控制器与腕部之间可能存在的内部信号。

## 根因修复还需要的判据

优先核实现场这根腕部线实际连接了哪些信号。可在全部断电后用线束型号、接头照片和原接线资料核对。外壳相同不代表内部接线相同。若不能确认，采用与该夹爪匹配的独立供电和 USB 进行隔离检查。若异常消失，要分别查腕部的信号和供电差异；若隔离后仍异常，要查 Pika 的 USB 转串口下游、控制板和电机反馈环。在完成对应修复之前，三轮整臂记录不能作为恢复整机运行的验收依据。[标准 Pika 接口说明，第 5.2 节](https://static.generation-robots.com/media/agilex-pika-user-manual.pdf#page=44)
