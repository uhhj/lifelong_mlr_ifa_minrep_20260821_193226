# Windows 上位机获取与核对

2026-12-02，操作人员通过松灵知识库的正式版附件启动了浏览器下载。已核对下载的包名与附件公布的大小，验证 ZIP 内文件的 CRC 后解压，并核对解压后的 SHA-256 与包内数据一致。归档仅记录文件元数据，未运行程序。[松灵 Windows 上位机下载页](https://agilexsupport.yuque.com/staff-hso6mo/xobvnt/zqqdzeszald0i0dz)

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `ArmRobotUA_V1.6.3.260828_release.zip` | 54,210,636 | `8a1fa30377e6bcaa267e198b8eab41029c3a96f40f4cb9bc4ddff8a896b785e9` |
| `ArmRobotUA_V1.6.3.260828_release.exe` | 60,643,854 | `ac9c88f9cbe013251e8b4b3124b18b88eb62ea6143a915b211be13df5cac1dd6` |

Windows 对正式包内可执行文件的 Authenticode 检查返回 `NotSigned`。表中哈希为本次本地计算值。

下载前又在服务器于北京时间 15:06:10.240 至 15:06:16.241 被动采样。绑定有效，接口速率 1 Mbit/s。收到 1,201 帧从臂 STOP 状态，每轴 120 帧驱动反馈均为失能。默认的主臂模式及目标报文、主机发送帧和 CAN 错误帧计数均为零。操作人员确认从臂持续通电、接回 CAN 后才给主臂通电，共线采样无法据此确定单台主臂的配置角色。
