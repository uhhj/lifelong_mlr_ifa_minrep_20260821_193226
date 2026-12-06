# PiPER USB-CAN 自动重连安装与只读验收

2026 年 12 月 6 日北京时间 21:45，在采集主机安装并启用 `piper-can-reconnect.service` 和 `piper-can-listener.service`。重连服务按已登记的 USB 设备身份找接口。原 `can0` 名称空闲时，可以把同一适配器的新实例命名为 `can0`，采用 1 Mbit/s 正常 CAN 模式。编号变化后，只收服务重新开 SocketCAN 套接字并原子更新 STOP 绑定。已确认接口在同一轮被现场设为 DOWN 时，服务保持该状态。[恢复与监听程序](source/service.py) · [安装程序](source/install.py)

监听由已有录制账户运行。在数据盘的 `diagnostics/piper_passive_autoreconnect` 下保存 CAN 时间戳记录，容量按 512 MiB 滚动。原 `stop_link.py`、`stop_panel.py` 和录制路径的校验入口沿用。机械臂使能、复位和遥操恢复由现场操作员确认执行。服务对 CAN 套接字只调用接收接口。[既有被动帧格式](../piper_intermittent_motion_watch_20261118/piper_watch.py)

## 现场只读验证

安装前，同一适配器已在 20:22 重插，`can0` 为索引 287、`DOWN/STOPPED`，STOP 绑定仍是 286。服务启动后恢复 `can0`，重新建立索引 287 的绑定，原 STOP 与录制的链路检查均通过。21:46 和 21:48 两次只读抽查，两个服务均处于 `active` 和 `enabled`，监听心跳持续更新，CAN 状态为 `ERROR-ACTIVE`，主机 CAN TX 均为零。抽查期间总线未收到关节或驱动反馈，机械臂反馈验证有待现场后续检查。[只读核查程序](source/verify_live.py) · [核查证据](evidence.json)

在主机上用模拟网络接口和套接字复查了拔出、同一身份以新索引出现、`can1` 更名、名称冲突、错误 USB 身份、原索引手动 DOWN，以及新实例的 STOP 绑定和监听重开。模拟不修改主机物理接口。本轮在启用服务后未主动拔插实物，实机读回覆盖服务启动时接管已经重插的适配器。[模拟复核](source/verify_reenumeration.py)
