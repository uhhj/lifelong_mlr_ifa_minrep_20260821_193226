# D435i 主相机通道核查

在 rlmi 只读枚举到 D435i 的 /dev/video0 为 Z16 深度通道，/dev/video2 提供灰度及交错双目格式，/dev/video4 提供 YUYV 彩色画面。录制代码根据 D435i 型号及像素格式选择主相机的彩色通道。

D435i 的边缘 RGB 镜头提供当前 B1 俯视画面。深度模块包含左右红外摄像头和一个红外投射器。当前 B1 录制和模型使用俯视 RGB 与腕部 RGB。

[RealSense D400 系列规格书](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf#page=22)
