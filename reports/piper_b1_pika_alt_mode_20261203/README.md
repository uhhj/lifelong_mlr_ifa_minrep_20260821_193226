# Pika 1.3.4 备用位置模式核验

2026-12-03。官方 ROS1 驱动的 `0x17` 位置速度模式已完成主机端编码核验。替换夹爪上的 30 轮实测、运动中失能测试和 CAN 开合实测均为 0 次。此记录只验收了主机编码。

## 官方驱动在内存串口写了什么

取固定提交的 `gripperCtrlHandler`、命令枚举、帧编码、宽度与角度换算函数，保留原 C++ 代码，使用内存容器接收其串口写入。在测试中将 `mit_mode` 设为 false，并模拟从已确认失能到已确认使能的反馈。按 55、52.5、60、40、60 mm 的顺序给入 30 轮消息，模拟消息时间间隔 2 秒。独立编解码核对了全部 150 个位置包，两个浮点速度字段也逐字节相符。两次复算生成相同结果。[复算程序](verify_posvel.py) · [编码结果](posvel_evidence.json)

| 回调输入或状态 | 内存串口结果 |
|---|---|
| 请求使能与已知状态不同 | 回调只写使能。本次模拟在后续收到已使能反馈后才送第二条消息。 |
| 首个位置请求带非零的新速度 | 先写 `0x0D`，同一个数重复两次，各为小端 float32，随后写 CR LF。内存测试用数 0.25，帧为 `0D 00 00 80 3E 00 00 80 3E 0D 0A`。 |
| 55 / 52.5 / 60 / 40 mm | `0x17` 后随一个小端 float32 绝对目标角（rad）与 CR LF，依次为 0.995410 / 0.958402 / 1.069137 / 0.769148 rad。例如 60 mm 为 `17 78 D9 88 3F 0D 0A`。 |
| 后续速度值相同 | 回调沿用主机缓存，只写新位置包。随后的失能请求产生单独的失能包。 |

在该回调中，`mit_mode` 直接选择位置命令码，发送 `0x17` 之前没有单独的模式切换包；本次捕获到 1 个使能包、1 个速度包、150 个 `0x17`、1 个失能包，`0x16` 和 `0x15` 均为 0。另需区分，完整 ROS 节点在初始化串口时还写 `0x0F` 电流设置，单夹爪 launch 的默认配置对应 1 A。内存测试只运行控制回调，没有将节点初始化帧或任何其他报文发送给设备。[ROS 位置控制回调](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L480-L554) · [节点初始化](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L290-L301) · [launch 配置](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/launch/open_single_gripper.launch)

## 实机条件

北京时间 15:40:02 起只读复核约 3 秒，COM5 返回 500 个完整电机回报，均为 88.8791 mm、零转速、失能，采样期间主机应用层写入为 0。首个 55 mm 目标相对于当前夹口将产生约 33.88 mm 的收小请求。现场确认可空载悬空并人工断能，缺少独立限制运动能量、隔离全行程的工装。[只读证据](passive_snapshot.json)

ROS 消息只将 `velocity` 定义为浮点数，驱动按数值下发。核查到的驱动、消息定义与产品手册未给出该字段在设备自报版本 1.3.4 上的速度单位、允许值、限速采纳回执或保证的最大速度。试验数 0.25 仅用于验证小端编码。上轮从主机完成失能写入至首个失能状态回报约为 101 ms，无法由此推出绕组断流的确切时刻。缺少经确认的物理速度约束时，已知的非预期全行程运动可在人员来得及干预之前发生，因此现场测试未开始。该结果不能判定 `0x17` 在实物上有效或失效。[消息定义](https://github.com/agilexrobotics/data_msgs/blob/868860123c40a0f7dc96984bb313fdc79afbaa8d/msg/Gripper.msg) · [上次停机证据](../piper_b1_pika_root_cause_audit_20261202/disable_protocol_review.md)

## CAN 与固件备选路径

替换后的夹爪同样是 Pika。其标准手册将 XT30 定义为 24 V 供电，CAN-H/L 针脚预留，控制经 USB Type-C。PiPER 的 `0x159` 是其原生夹爪控制帧；在现有 Pika 接线上没有确认它能独立控制这只夹爪。要评价原配 CAN 通道，需有匹配的 PiPER 原生 CAN 夹爪或这套具体硬件的受支持 CAN 控制说明。此次没有更换夹爪固件，亦未触发以已验证 `0x17` 失效为条件的备选试验。[Pika 接口定义，第 56 页](https://cdn.shopify.com/s/files/1/0551/0630/6141/files/Pika_Product_User_Manual_beta_EN_ROS1.pdf?v=1792488910#page=56) · [PiPER 官方 CAN 说明](https://github.com/agilexrobotics/piper_sdk/blob/master/assets/double_piper.MD)
