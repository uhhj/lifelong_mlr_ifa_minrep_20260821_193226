# LIBERO 公开实现中的观测与动作时序

2026-12-23。核对范围为公开数据生成与训练代码、官方文件指针及已有验收记录。未运行训练或仿真。检查样本按与研究的关联选取，多个算法共享代码，不能据此估计全领域发生比例。

## 数据来源

[官方生成器](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/scripts/create_dataset.py#L164-L243) 先执行动作再保存返回的观测，同索引处的动作已经执行。[官方讨论 #54](https://github.com/Lifelong-Robot-Learning/LIBERO/issues/54) 在 2024 年 12 月提出该问题。贡献者于 2025 年 5 月指出公开逻辑有问题，也说明无法复查早期制作脚本。

[官方文件库](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) 的 OBJECT 和 GOAL 各四份增量任务 HDF5 文件指针 SHA-256 与三个种子的历史输入记录全部一致。check_pointers.py 只获取公开清单。结合[先前审计](../libero_alignment_audit_20261223/REPORT.md)中去重后 80 条示范的 10600 对相邻本体状态，可以确认所用公开文件中 obs[u] 的关节和夹爪状态与 states[u+1] 一致。没有直接验证所有 RGB 帧或所有 LIBERO 文件。

## 公开代码路径

- 官方 LIBERO 的[数据加载](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/lifelong/datasets.py#L39-L51)使用 [robomimic 0.2.0](https://github.com/ARISE-Initiative/robomimic/blob/v0.2.0/robomimic/utils/dataset.py#L383-L400) 同索引提取动作和观测。[公共策略损失](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/lifelong/models/base_policy.py#L106-L110)直接监督该动作。[Sequential、ER、EWC、PackNet 和 Multitask](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/master/libero/lifelong/algos)共享此路径。
- MLR+IFA 的[加载器](https://github.com/yfqi/lifelong_mlr_ifa/blob/main/libero/lifelong/datasets.py#L41-L50)、[保存及监督](https://github.com/yfqi/lifelong_mlr_ifa/blob/main/libero/lifelong/models/base_policy.py#L124-L143)及 [GMMHead](https://github.com/yfqi/lifelong_mlr_ifa/blob/main/libero/lifelong/models/policy_head.py#L103-L106)对应末帧与末动作同索引。
- LOTUS 的[低层技能数据](https://github.com/UT-Austin-RPL/Lotus/blob/ce38726a6f2530b140eaba17b62ccdc849daafd8/lotus/lifelong/datasets.py#L329-L348)以相同区间读取图像、机器人状态和动作。[子技能训练](https://github.com/UT-Austin-RPL/Lotus/blob/ce38726a6f2530b140eaba17b62ccdc849daafd8/lotus/lifelong/algos/skill.py#L14-L62)与高层子目标区分。
- DMPEL 的[数据加载](https://github.com/HarryLui98/DMPEL/blob/main/libero/lifelong/datasets.py#L40-L56)及[策略损失](https://github.com/HarryLui98/DMPEL/blob/main/libero/lifelong/models/bc_foundation_dmpel_policy.py)也未发现目标移位。上述结论以采用原版公开 HDF5 和所查代码为条件，无法验证各论文未公开的实际制数与运行版本。
- [OpenVLA 的重生成脚本](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/regenerate_libero_dataset.py#L121-L159)先记录当前观测与所选动作，再执行动作。[OpenVLA-OFT](https://github.com/moojink/openvla-oft/blob/main/LIBERO.md) 与 [openpi 的转换示例](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/convert_libero_data_to_lerobot.py#L14-L84) 指向 OpenVLA 修改版数据。该路径不能套用原版的加一操作。

## 解释边界

同索引是否正确由观测采集时刻决定。对这里验证的原版 HDF5，使用下一索引动作是因果配对修正。有效窗口掩码与动作移位在现有配对实验中同时改变。建议单列该训练设置，并以同标签、同掩码、同评估的实验衡量其余模块的增益。
