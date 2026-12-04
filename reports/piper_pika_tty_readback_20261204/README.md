# rlmi 夹爪物理串口配置与控制板目标回读

2026 年 12 月 4 日北京时间 12:56–13:04 核对 rlmi 原 Pika。物理设备为 ttyUSB0，USB 标识 1a86:7522，驱动 ch341-uart。遍历系统文件描述符时无占用，后续内核快照也显示 tty 已关闭。本次未打开物理 tty、未改变握手线、未读写 CAN。对 USB 转接芯片仅发出五笔 EP0 控制 IN 查询，未对夹爪控制板发送串口字节。

## 与官方 ROS1 直连逐项比较

| 项目 | 官方节点请求 | rlmi 物理端读数 |
|---|---|---|
| 收发波特率 | 460800 | Linux 保存的输入和输出均为 460800，CH341 驱动缓存也是 460800 |
| 数据位、校验、停止位 | 8、无、1 | Linux 位标志为 8N1，芯片 LCR 也为 0xC3，对应 8N1 并启用收发 |
| 硬件流控 | 无 | CRTSCTS 关闭，芯片流控寄存器读回 00 00 |
| 软件流控 | 无 | IXON、IXOFF、IXANY 均关闭 |
| DTR、RTS | 节点没有显式指定电平 | 驱动缓存 mcr 为 0x00，查询时 DTR、RTS 均未置位；HUPCL 开启 |

官方源码按 460800、8 位、单停止位、无校验和无流控逐项设置。无硬件流控只能说明 RTS 不用于自动流控，不能推定打开串口时的 DTR/RTS 电平。[官方初始化](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L264-L273)

主机证据取自当前内核为 usbserial 的 188:0 端口保存的串口参数，以及同一 ttyUSB0 对应的 CH341 驱动缓存，只取该端口的命名字段。四个 termios 标志字依次为 0x4、0x0、0x1CB4、0x0，线路规程为 0。芯片回读版本字节 0x31 属于 USB 转接芯片。分频寄存器为 03 F3，按 Linux 驱动的 48 MHz 名义时钟对应 461538.46 bit/s，是请求 460800 时的分频舍入（约 +0.16%），没有做实体时钟测量。驱动缓存的 LCR 和版本与芯片回读一致。Linux 的 TIOCMGET 对 DTR 和 RTS 同样取驱动 mcr 输出位；没有示波器或故障当时的电平观测。三份历史台架抓包按 bulk 端点过滤，无法复原当时的控制线切换。[Linux CH341 驱动](https://github.com/torvalds/linux/blob/v6.8/drivers/usb/serial/ch341.c) · [现场数值与采样时间](evidence.json)

## 能否读到板内采纳的目标角

核对了 rlmi 桌面 B1 程序实际引用的 Python SDK、台架的官方 ROS1 源码及二进制哈希、ROS 消息定义和三份原始抓包的字段清单。

| 所见接口 | 值的来源 |
|---|---|
| Python get_motor_position()、get_gripper_distance() | 当前反馈的 motor.Position 及其换算开度 |
| ROS /gripper/data.angle | 节点从上行电机位置生成的反馈角；另一条 AS5047 分支使用编码器回报 |
| ROS /gripper/ctrl、lastCommandAngle、下行 0x17 | 主机请求及本地发送后保存的角度 |
| Python get_version() / GET_INFO | 设备版本等信息查询，未见控制目标字段 |

成功轮、三次写入无响应轮及第四次 66 mm 无响应轮的 1743、740、3611 份完整电机对象共 6094 份。每份都只有实际位置、转速、电机电流、电压、驱动温度、电机温度、状态字、母线电流。当前公开接口和实际回包均未提供固件 1.3.4 对某一条位置指令采纳的目标角或应用层确认。12:35 一轮可验证 52.700 mm 对应的位置包已提交、反馈持续在 40.041 mm，无法由此区分板端未采纳和采纳后驱动未执行。[SDK 读取实现](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/pika/gripper.py#L162-L238) · [官方 ROS 消息](https://github.com/agilexrobotics/data_msgs/blob/868860123c40a0f7dc96984bb313fdc79afbaa8d/msg/Gripper.msg) · [三份抓包对照](../piper_pika_three_way_20261204/comparison.json)

现场 SDK gripper.py 的 SHA-256 为 b2c66a0d9cd049226cce92d3ef6111cec40815f022ecb1fe06e6f9adad18720f，serial_comm.py 为 2a516fe9eb00289a45258103d87d5aba65a835428b792575501072127b6ba3e1。台架官方 C++ 源码为 12b2d1d054db45dd951f5285e528361d65f1e1fee6a0e63f4c394ca8f0f1f22f，实机使用的二进制为 b0bece3743b96c7a9ceb8f5a1bb75e1d52203e675e2268b22c2275d7d2a32fd0。可用 decode.py 对三个留存的只读快照复算标志、分频和电平状态。
