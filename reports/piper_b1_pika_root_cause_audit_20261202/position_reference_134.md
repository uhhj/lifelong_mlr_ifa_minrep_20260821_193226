# Pika 1.3.4 的位置目标与实际反馈

两台夹爪在设备信息中都自报 `Pika_Gripper / 1.3.4`。已查清主机控制接口的约定。异常时板内采纳的目标仍无法从现有回包识别。此次仅分析公开资料与既有采集文件。

## 主机向夹爪发了什么

松灵 Python SDK 的 `set_gripper_distance` 接受两指总开度（mm），按连杆几何反解相对于夹爪零位的电机目标位置（rad）。`set_motor_angle` 将该角写入 `0x16 + float32 小端 + CR LF`。官方手动示例将 0、30、60、90、60、30、0 mm 作为各步开度，每次写一条，等两秒再读位置。遥操示例也将主夹爪当前编码器角直接作为从夹爪目标。现场缓存的 `gripper.py` 和 `serial_comm.py` 与官方提交逐字节相同。[API 定义](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/API_Doc.md#L909-L927) · [手动示例](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/examples/gripper/quickly_ctrl_gripper.py#L26-L52) · [遥操示例](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/examples/sense_control_gripper.py#L50-L62)

公开 ROS 驱动将 22 称为 MIT 位置模式，23 称为位置速度模式。单夹爪 launch 默认选择前者。提取该提交的两段几何换算函数离线编译并以米传入总开度。52.59 mm 与 60 mm 在 ROS 中分别为 0.959745 和 1.069137 rad，现场 Python 发出 0.959729 和 1.069263 rad。两个接口在这些目标上对角度单位、参考方向和开度的解释一致。ROS 另有启动时写电流限制的步骤，默认配置传入 1 A，官方 Python 快速示例没有这步。此次资料未给出这两只夹爪当时有效的限流值或位置环参数，不能用源代码差异推断欠缺该初始化造成了超调。[ROS 模式与数据帧](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L42-L50) · [ROS 初始化](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L290-L300) · [单夹爪默认配置](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/launch/open_single_gripper.launch)

## 指令发出后实际走到哪里

| 更换设备后的动作 | 发令前反馈 | 主机位置参数 | 完整回包里的电机位置 |
|---|---:|---:|---|
| 收至 52.59 mm | 1.0041 rad | 0.959729 rad | 稳定在 0.9616 rad，对应 52.715 mm |
| 张至 60.00 mm | 0.9616 rad | 1.069263 rad | 第 46.9 ms 为 1.0600 rad、+681 mA；第 51.9 ms 为 1.1082 rad、+707 mA；最高 1.5203 rad，对应 88.89 mm |

第一条参数为正，电机实际朝较小的角度走。这与“每条都把参数作为正向增量叠加”的解释矛盾。旧夹爪手动请求 40 mm（0.7691 rad）也有相反结果，一次稳定在 40.221 mm，一次在请求收小后向外到 80.172 mm。新机触发保护的是张开目标，现场目击夹指张到接近全开。两机共同表现为异常向外运动，只有旧机记录证明收小目标下的反向运动。[旧机同目标对照](../pika_usb_open_20261127/outcomes.json) · [新机现场核对](replacement_windows_20261203.md)

## 板内目标是否可读

- 原设备四轮的 USB 下行逐条解出 199 个位置包。在对应执行窗口内，USB 上行包含 1,642 个完整电机回报。新设备三段串口数据包含 2,690 个完整电机回报，其中实测窗口占 695 帧。两边均未找到实际采纳目标、目标序号或位置命令逐包回显。新机执行原始流中有一个夹在文本片段中的 NUL 字节，未形成可解码的目标回执。旧机取自独立 USB 抓包，新机取自主机串口写入记录和接收字节。
- `motor.Position`、`motor.Speed` 和 `motor.Current` 分别是实际角度、速度和反馈相电流。ROS 的 `lastCommandAngle` 在主机完成串口写入时赋值，`gripper.angle` 则取自接收到的 `motor.Position`。两者均不能证明板端解码器把哪个数交给位置环。Python 的上层开度函数求解后未传递内层写入函数的返回值，即使显示成功也不是目标接纳回执。[Python 写入路径](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/pika/gripper.py#L476-L482) · [ROS 记录发送角](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L460-L466) · [ROS 读取实际角](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/sensor_tools/src/serial_gripper_imu.cpp#L755-L772)
- 核查的官方 SDK 和 ROS 仓库没有发布能对应到设备自报 1.3.4 的板端位置命令处理源码，公开接口未见读回板端位置设定值的命令。现有证据足以否定持续性相对增量解释，仍无法区分偶发采纳错目标与目标正确但位置环跟踪失常。要区分两者，需要看到串口解码之后送入位置环或控制板送给电机驱动的目标并与实际角对时。从最终位置反推目标会把过冲和目标混为一谈。

[离线复算程序](position_reference_audit.py) · [复算结果](position_reference_evidence.json)
