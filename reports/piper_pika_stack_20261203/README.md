# B1 纯 ODE 的 Pika 软件栈与位置报文

2026 年 12 月 3 日只读核对 rlmi 桌面策略台入口和实际安装的源码。纯 ODE 分支创建 `StreamGripper`，沿用 `B1Gripper` 打开的 `ObservedGripper`。该类继承松灵 `pika.gripper.Gripper`，通过官方开度反解及串口编码发送位置。执行台负责调度目标、记录反馈和停机。六轴经 CAN 下发。实际目录中的 `gripper.py` 和 `serial_comm.py` 的 SHA-256 与离线核验的官方提交文件一致。[SDK 位置编码](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/pika/gripper.py) · [串口参数与封包](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/pika/serial_comm.py)

对 12 月 2 日 23:13:46 停机的整轮记录，将执行台每笔已写完的目标开度重新送入同版官方 SDK 的内存发送函数，按顺序与 USB 抓包的下行载荷逐字节比较。41 条位置命令的七个字节全部相同。抓包还包含使能和失能各一条，执行窗口内设零命令为零。最后一个 SDK 请求为 58.89047 mm，七字节为 `16 E2 C9 86 3F 0D 0A`，解码为 1.053036 rad，SDK 反算 58.90748 mm。随后在请求整臂 STOP 前回报的开度已达到 78.90676 mm。[可复算结果](evidence.json) · [逐帧时序图](../piper_pika_support_plots_20261203/README.md)

公开的 0x16 应用层载荷包含操作码、小端 float32 目标角和 CR LF 帧尾，没有目标序号、应用层校验和或速度、阻尼字段。接收端回传电机位置、速度、电流与状态，本次可见字段中没有位置环实际采纳的目标角或保存的零位偏置。闭合时回报角与软件零位不符仍需要独立辨别零位偏移和反馈滞留。ROS 源码给出了 0x17 位置速度命令，其实物效果尚未验证。[模式与回读核查](../piper_b1_pika_root_cause_audit_20261202/position_reference_134.md) · [闭合观察](../piper_pika_closed_reference_20261203/README.md)

复算命令为 `python -B replay.py FIELD SDK_SOURCE`。FIELD 指归档的 pika.jsonl、timeline.txt、pika.pcap 所在目录，SDK_SOURCE 指两个固定哈希的 Python 模块所在目录。串口写入只收集到内存，没有操作现场设备。[复算程序](replay.py)
