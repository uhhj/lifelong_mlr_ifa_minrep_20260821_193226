# 离线复核方法

公开复算仅依赖 Python 标准库。在本目录运行 `python -B review.py`。程序展开每条事件记录，比对现场和两种回放的首次闭爪、八次开合序列、训练更新总数、候选排序和逐轮运动汇总，并校验文件摘要。

## 私有环境下的完整复算

原始实验使用独立工作目录，位于设备工程目录下的 `offline_training` 中。若在同版私有环境复算，将本目录代码放在一个新的同级实验目录，使用原 PyTorch、CUDA、OpenCV、SciPy 和 NumPy 环境。保留原目录与全部旧权重。所有运行均使用录制归档，调用部署目录里的纯预测、几何及指令计算函数。无需打开相机、总线、夹爪或上位机。公开代码不包含私有归档、第三方权重和全部历史工程。复算会在新实验目录产生私有中间文件。原运行使用的环境包含以下设置。

```sh
export PYTHONPATH='' PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -B preflight.py
python -B common_stage.py
python -B archive_features.py
python -B jaw_replay.py
python -B recode.py
python -B challenges.py val train
python -B fit_contact.py joint --smoke
python -B tournament.py
python -B heldout_check.py
python -B staged_replay.py
python -B open_sensitivity.py
python -B paired_offsets.py val train
python -B fit_offset.py offset --smoke
python -B refine_select.py
python -B anchor_fit.py anchor --smoke
python -B anchor_select.py
python -B candidate.py --select
python -B final_replay.py
python -B response_model.py
python -B motion_core.py
python -B recursive.py paired
python -B exchange.py
python -B finger_sensitivity.py
python -B approach_horizon.py
python -B offline_export.py
python -B open_motion.py
python -B case_metrics.py
python -B audit_evidence.py
```

`preflight.py` 把最初的输入检查整理成了独立入口，检查录制索引、两个六轴专家及 A23 和原策略台文件摘要。归档特征仅供回放。训练读取按示范划分的缓存，原版 A23 夹爪分类器和 I2 增量模型的参数均不参与优化。训练代码里的后撤、缓慢接近、开度变化和错配图像条件仅用于构造样本。验证分数、扰动距离和 2 mm 统计线不传入执行逻辑。

使用既有的 A23 分类器配合导出的修正模块。离线清单 `offline_bundle.json` 引用两套原六轴权重、原 A23、选中的修正层与导出文件。仅用原 A23 或单独用一个修正层都不能复现完整策略。模型输出闭爪意图时仍按原阶段映射为 5 或 30 mm，张开为 55 mm。首个把手闭爪意图确定六轴交接，随后不再切回 Steady。归档回放和现场闭环轨迹可能分离。

复核代码按原实验配置和模型选择编写。GPU 并行数值、模型序列化字节及时间戳可能有差异，若重新训练得到其他入选轮次，应另报结果。验证现有产物时可直接使用经摘要核验的原训练目录，根据需要独立运行末尾的核验脚本。

## 数值口径

- `evidence.json` 的首闭标称位置取图像时刻的六轴反馈，`near_target` 内每个方案依次记录原始目标相对图像时刻、处理后目标相对下发前时刻的平均 X、Y、Z 差值。索引区间为左闭右开。
- `motion.json` 中 `steady` 和 `sustain` 各自全程使用单一六轴模型。`hybrid` 使用原 A23 分段。`refined` 使用 Retain 分段。六步窗口使用实际命令时戳，回填每一个历史观测槽。响应模型由另 15 条历史记录估计，另 5 条用于误差核验。真实作用力不在该模型内。
- `training.json` 中合成压力测试计数是相同开爪初态下给出闭爪分类的样本数。前 5 组和第 8～11 组希望不闭合，第 6、7、12、13 组希望闭合。数字反映所构造的条件。原示范开合指标使用完整的时序记忆。
- `sensitivity.json` 的 `open` 依次是实测开度以及旧指令后用 53、54、55、56、57 mm 覆盖开度的首闭窗口。图像仍按旧策略录制。换入张开腕图只匹配名义前伸位置，物块和背景可能不同。
- 本机 HTML 采用 `render26.py` 和 `viewer26.html.in` 在私有数据上生成。原始双路关键帧取对应下发记录的场景图，命名为 `snap25_记录编号_窗口编号.jpg` 或 `snap26_记录编号_窗口编号.jpg`。将该目录、`viewer_private.json` 和目标 HTML 的路径依次传给渲染脚本。输出含现场图像，仅供本地查看。
