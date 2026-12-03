# Pika 1.3.4 的速度基准和 84 mm 微步

在这次核对的官方 ROS 驱动、启动文件和配套示例里，未找到 `0x0D` 的非零默认值、适用于固件 1.3.4 的单位或带载速度上界。默认夹爪消息在位置速度模式下可以发出位置目标，同时完全跳过速度写入。本次实际硬件指令数为零，实体微步、两档对照和 30 轮开合均未进行。[内存回放数值](evidence.json)

## 从哪里读到速度

核对锁定提交的 `pika_ros`（ROS1 master）的 C++、头文件、launch、YAML、脚本与文档，另对照 ros2 和 backpack-ros2 的夹爪节点与启动文件，以及所引用的消息定义、采集回放和遥操作源码。ROS1 的夹爪类、成员、命令枚举与两个写入回调都定义在同一份 cpp 中。其单夹爪、多夹爪、传感器加夹爪这三个启动文件均将 `ctrl_rate` 设为 50 Hz、`mit_mode` 设为 true、`motor_current_limit` 设为 1000。它们没有配置夹爪目标速度。ROS2 的两个分支也从消息读取 `velocity`。[单夹爪启动文件](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/launch/open_single_gripper.launch#L10-L21) · [ROS2 驱动](https://github.com/agilexrobotics/pika_ros/blob/c5ed80871af61b1e797b8ef1c56285a8ac29635b/src/sensor_tools/src/serial_gripper_imu.cpp#L478-L540)

| 读到的数字或开关 | 源码实际用途 |
|---|---|
| `velocity = -1` | 主机的“上次速度”缓存初值。串口初始化没有把它发成速度目标。 |
| 新消息的 `velocity = 0` | 速度字段未填或显式为零，回调均跳过 `0x0D`；已有速度设置也不会由此清零。 |
| `mit_mode=false` | 在夹爪控制回调选择位置命令码 `0x17`。对已使能状态，有新的非零速度时同一次回调依次写 `0x0D`、`0x17`，没有单独切模包或等待速度生效回执。 |
| Python 文档的 `set_velocity(10.0)` | 对应官方 Python SDK 的另一个命令 `0x15`，含一个浮点数。ROS 的 `0x0D` 含两个浮点数。反馈字段 `Speed` 的单位也不能直接移用到下行参数。 |

[ROS 节点初值](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L190-L225) · [ROS 夹爪回调](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L480-L551) · [消息定义](https://github.com/agilexrobotics/data_msgs/blob/868860123c40a0f7dc96984bb313fdc79afbaa8d/msg/Gripper.msg) · [ROS 回放示例](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/scripts/data_publish.py#L301-L308) · [Python SDK 速度方法](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/pika/gripper.py#L485-L499)

## 把 84 mm 目标送入内存串口

用与前次核验相同哈希的官方 ROS1 C++ 回调，模拟已使能反馈，以内存容器接收串口写入。八个用例的 84 mm 位置字节均与独立宽度换算相符。默认速度为 0 的首条消息只写一个位置包。将消息速度设为可精确表示的 0.25 时，第一次写速度和位置，第二次只写位置。接着发 0 也只有位置。选 0.2 或 0.6 作编码样例，即使前后两条消息值相同，两次也均写速度和位置。原因是 ROS 消息字段为 float64，上次速度缓存在 float32 中，以原始精度比较时，这两个小数与缓存值不等。前次“同值不重发”的结果仅覆盖可精确表示的 0.25。这些用例都不能给出任何数值在电机上的真实转速、响应或安全上界。两次编译执行产生相同输出。[复算程序](check_speed.py) · [逐包输出](evidence.json)

## 实物条件

前次被动记录显示 88.88 mm。84 mm 目标对应请求收拢 4.88 mm。上一次接近全开是实际观测到的停留位置；没有独立测得它与机械极限的间隙。ROS1 回调本身允许传入最高 98 mm 的距离，再限制目标角，这也不能用来推定实物的机械行程。小目标差不限制驱动电流、实际速度或堵转力。既有记录中，旧夹爪在相邻请求改变不到 0.3 mm 时已有大幅反向运动；这是之前 `0x16` 的记录，不能用来判定 `0x17` 已失效。新夹爪上次从发出 60 mm 请求到反馈接近全开只用了约 0.14 秒。目前只有空载悬空和人工断能，缺少可独立限制运动能量并隔离行程的条件。实物结果维持未验证。单向微步或两个不同峰速即使将来能测得，也只能支持该区间的响应比较，要宣称具有速度上界仍需有适用范围和上限证据。[上次实物时序](../piper_b1_pika_root_cause_audit_20261202/disable_protocol_review.md) · [被动基线](../piper_b1_pika_alt_mode_20261203/passive_snapshot.json)

复算环境为带 C++17 编译器的 Linux 和锁定提交的 pika_ros 源码。将本报告和相邻的前一份协议报告保存在同一父目录，以 `python3 -B check_speed.py PATH_TO_PIKA_ROS` 运行。
