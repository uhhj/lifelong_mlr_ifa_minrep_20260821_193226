# PiPER 实验目录占用核对

2026-12-08 14:01 北京时间。按同一文件系统实际分配块一次统计项目，硬链接只计一次。目录层级相互包含。没有删除、迁移或更改实验文件。

| 项目内路径 | GiB | 内容 |
|---|---:|---|
| agilex_data_tools | 496.292 | 采集和实测工具总目录 |
| agilex_data_tools/policy_runs | 431.837 | 策略台会话与画面 |
| agilex_data_tools/recordings | 14.788 | 420 个带同步记录的录制目录，含多种任务 |
| agilex_data_tools/expert_sets | 6.375 | 整理后的示范集，I1 v2 和 v3 各有 77 份采样文件 |
| agilex_data_tools/offline_diagnostics | 38.825 | B 系列训练与诊断，包含策略台在用的两份 B1 权重 |
| agilex_data_tools/batches | 2.368 | B1 批次 |
| agilex_data_tools/offline_training | 1.412 | 历史目标模型 |
| offline_diagnostics | 12.285 | I1 新旧训练目录，含策略台 B、C 的第 15 轮权重 |
| diagnostics | 8.186 | 设备、现场异常与部署核验记录 |
| official_ui_teleop_v1 | 0.543 | 上位机与遥操作程序 |

读取策略台目录确认四份权重路径均有效。相同目录名 offline_diagnostics 出现在两层，不能按名称整体清理。关于旧预览图像的筛选依据见[逐条核查](../piper_preview_storage_20261208/README.md)。

[汇总证据](evidence.json)保留字节数。复核时在项目父目录运行 du -x -B1 --max-depth=4 并指定项目父目录为统计根。对照 recordings 各子目录的 alignment.jsonl、两个 sampling 目录的文件数和策略台清单中四个 checkpoint 路径。不同遍历次序可能改变硬链接归属。
