# 双相机逐帧时序记录

策略台每次启动新的只读预览时创建两份逐帧日志。执行阶段沿用同一组日志。每个角色单独记录，包含未被八帧窗口选中的图像。现有窗口归档中的相机角色、软件序号和主机返回时间可唯一定位对应记录。

| 文件或字段 | 含义 |
|---|---|
| `camera_timing_external.jsonl`、`camera_timing_wrist.jsonl` | 各次预览归档目录下的俯视和腕部日志 |
| `sequence`、`read_started_monotonic_ns`、`host_monotonic_ns` | 上位机交付序号、读取开始和成功返回时刻。按角色及后两份档案共同的 `sequence` 和 `host_monotonic_ns` 与 `inputs.jsonl` 关联 |
| `device_frame_counter` | Intel Capture Timing 块声明有效的 32 位硬件帧号 |
| `device_pts_us` | 摄像机硬件时钟上的 UVC PTS，以微秒计。两台设备分别计时，32 位字段按模 2³² 求相邻差 |
| `usb_packet_host_ns`、`usb_sof` | UVC 驱动收到载荷头部时的主机时刻及 USB 帧号。头行记录该机驱动选用的时钟 |
| `v4l2_sequence`、`v4l2_timestamp_us`、`v4l2_buffer_flags` | 驱动元数据缓冲序号、同一 RGB 缓冲的 V4L2 时间戳，以及时钟来源标志。该机验证时域为 CLOCK_MONOTONIC |
| `metadata_status`、`diagnostic_queue_drops` | 匹配或缺失原因，及结束时诊断写入队列遗漏的记录数 |

像素仍由原 OpenCV V4L2 路径读取。在打开 RGB 缓冲之前，另开同一 UVC 流的元数据节点并协商 D4XX。仅同一路 RGB 缓冲和元数据缓冲的 V4L2 时间戳精确相同才关联。没有对应 RGB 读取的元数据以 `metadata_only` 单列。缺失的硬件字段记空，诊断失败不阻止原收图。对一次新运行的间隔归因时，先确认日志末尾的写入遗漏数和匹配率，再沿硬件计数、设备 PTS、内核收包时刻、应用返回时刻逐层对照。一次上位机间隔本身无法判定相机损坏。

## 安装和验证

`station_camera_timing.patch` 是原采集类和策略台调用处的差异。将 `camera_timing.py` 和 `camera_metadata.c` 放在项目的 `synchronized_capture/`，在同一目录执行 `cc -std=gnu11 -O2 -shared -fPIC camera_metadata.c -o _camera_metadata.so`。线上已编译安装，原文件已保存，新的预览进程加载修改。

`verification.json` 保存已安装文件的 SHA-256 和三组验证统计。直接运行策略台相机预览握手，俯视 229/229、腕部 222/222 帧均获得匹配的硬件帧号和设备时刻，诊断队列遗漏为零。另用真实相机、合成状态和占位预测输出验证归档关联，16 个推理窗口的两路各 125 份窗口条目均与新日志对应。注入元数据不可读、初始化失败、无效驱动时间戳、目录不可写及写盘空间不足时，原相机线程仍持续交付帧。验证从未启动执行器进程。

字段定义依据 Linux D4XX、标准 UVC 元数据、V4L2 缓冲文档，以及 OpenCV 和 librealsense 的读取实现。[Linux D4XX](https://docs.kernel.org/userspace-api/media/v4l/metafmt-d4xx.html) · [UVC 元数据](https://docs.kernel.org/userspace-api/media/v4l/metafmt-uvc.html) · [V4L2 缓冲标志](https://docs.kernel.org/userspace-api/media/v4l/buffer.html) · [OpenCV V4L2 取帧](https://github.com/opencv/opencv/blob/4.13.0/modules/videoio/src/cap_v4l.cpp) · [RealSense 硬件时刻](https://github.com/realsenseai/librealsense/blob/master/src/ds/ds-timestamp.cpp)
