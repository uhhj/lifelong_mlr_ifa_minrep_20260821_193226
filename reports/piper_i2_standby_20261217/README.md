# I2 预览待机提示核对

2026-12-17 12:57:31 北京时间，现场原有 I2 预览运行中。2 秒被动监听 401 个 0x2A1 状态报文，均为全零。每个驱动 40 个报文，状态字节均为 0x40。接收增量 4678，发送增量零。按现场 SDK 的 arm_feedback_status.py，控制模式为待机，运动反馈为 MOVE P，机械臂状态正常，错误码为零。

bus.py 的 mode_ok 要求 CAN_CTRL 和 MOVE_J。runner.py 预览和开始执行前均先调用 ready，后者在模式不符时退出，未到达 start_joint_mode。上位机 EnableArm 与 Joint Control 的 MotionCtrl_2 是不同调用。同期 J2 反馈约 −1.92°，低于现有反馈检查下限 −1°，属于另一项检查。未改变任何配置或控制状态。
