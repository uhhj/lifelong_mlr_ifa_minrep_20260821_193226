# PiPER 双臂示教与 Windows 接口核对

2026-12-02，Windows 即插即用设备显示 `candleLight USB to CAN adapter`，USB 标识 `1D50:606F`。CAN 接口的服务为 `WINUSB`，配置错误码为 0。独立复读设备状态为 `OK`。本次只读取 Windows 设备枚举，机械臂供电、当前角色、急停、使能和 CAN 链路均未实测。

松灵双臂教程将主从角色配置在各机械臂上。角色已正确配置、两臂 CAN 已互通时，由主臂直接发出跟随目标。官方冷启动顺序是先从臂、后主臂。换 USB 所在的电脑本身无需重写主从角色。[官方双臂教程](https://github.com/agilexrobotics/piper_sdk/blob/master/assets/double_piper.MD)

在 Windows 上查看状态或设置角色可用 ArmRobotUA。产品手册第 3.1 节有下载入口，第 3.2 节介绍机械臂通讯，第 3.10 节介绍联动控制。[PiPER 产品手册](https://cdn.shopify.com/s/files/1/0551/0630/6141/files/PIPER_Product_User_Manual_EN_1.pdf?v=1794214904#page=39)

现有示教录制台从服务器的 `can0` 获取官方直连数据。把唯一的 USB-CAN 移到 Windows 后，服务器录制与软件 STOP 均失去这条 CAN 通道。正式采集需恢复该连接。[直连录制程序](../piper_direct_recorder_20261119/source/capture.py)
