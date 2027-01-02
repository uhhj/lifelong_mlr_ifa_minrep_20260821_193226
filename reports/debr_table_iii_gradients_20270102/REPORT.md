# DEBR 表 III 的 EX 梯度与新任务梯度

**核验范围**　原两套件各 3 个训练种子、3 次有回放的任务过渡，共 18 个学习前位置。三种选择器均能与原实验匹配的有 13 个。主比较限于两个套件、三次过渡都齐全的种子 42、43，另列 GOAL 种子 41 的 T7。其余 5 个位置排除。以下梯度不代表完整的三个种子。

**结论**　在这个可核验子集里，RA-Coreset 相对 Random 的冲突率在 OBJECT 高 1.18 个百分点，在 GOAL 高 4.95 个百分点。12 个种子与任务组合中，有 2 个更低、1 个持平、9 个更高。观察结果不支持以普遍减少方向冲突来解释 RA 加入 EX 后的闭环收益。种子 41 的缺失尤其重要，它对两个套件的 AUC 增益都有较大贡献。

## 1. 同一消融实验的配对结果

取学习当前任务前的权重。每个种子与任务先计算首轮共同有效批次上的均值，之后对每套件的 6 个单元等权。表中余弦越接近 1，两个梯度的方向越一致。负余弦计为冲突。

|套件|选择器|配对平均余弦|冲突率|负值批数 / 共同批数|合并计数比例|全量余弦|
|---|---|---:|---:|---:|---:|---:|
|OBJECT|Random|0.00734|44.16%|783 / 1,769|44.26%|0.06619|
|OBJECT|K-Center|0.00556|45.65%|811 / 1,769|45.85%|0.05077|
|OBJECT|RA-Coreset|0.00800|45.34%|808 / 1,769|45.68%|0.02456|
|GOAL|Random|0.00451|50.20%|649 / 1,304|49.77%|0.03827|
|GOAL|K-Center|0.00354|52.03%|666 / 1,304|51.07%|0.03435|
|GOAL|RA-Coreset|0.00201|55.16%|713 / 1,304|54.68%|0.03715|

各阶段批次数不同，合并比例为负值总数除以总批数。全量余弦在同一权重下先分别对全部有效新窗口和旧记忆求平均梯度再求夹角，最后对六个单元等权。它与批次平均余弦是不同的统计量。平均余弦和冲突频率也可以同时增加，例如 OBJECT 上 RA 与 Random 的比较。

**单列的第 13 个位置**　GOAL 种子 41 的 T7 起点有 136 个配对批次。Random 为 −0.00047 和 68.38%，K-Center 为 −0.00067 和 71.32%，RA 为 −0.00100 和 64.71%。该位置的 RA 冲突率比 Random 低 3.68 个百分点。这个种子另两个起点缺失，单一阶段不可代表全程。

## 2. 与原消融表的关系

从 18 组加 EX 和 18 组不加 EX 的既有成败记录按阶段与任务复算。表 III 的 FWT、NBT、AUC、样本标准差及相对表 II 对齐行的 ΔAUC 均与稿件显示精度一致。完整消融表使用三个种子。下表最后两列专门说明梯度可用子集与完整消融表的收益差异，单位为百分点。

|套件|选择器|原表三种子加 EX 的 AUC|三种子 ΔAUC|仅种子 41 的 ΔAUC|种子 42、43 的 ΔAUC|
|---|---|---:|---:|---:|---:|
|OBJECT|Random|81.0 ± 4.9|−1.22|−3.65|0.00|
|OBJECT|K-Center|80.3 ± 1.2|+2.78|+15.42|−3.54|
|OBJECT|RA-Coreset|85.0 ± 3.1|+7.29|+16.25|+2.81|
|GOAL|Random|78.6 ± 4.3|−1.22|−5.00|+0.68|
|GOAL|K-Center|75.9 ± 8.0|−5.38|−9.38|−3.39|
|GOAL|RA-Coreset|82.5 ± 7.1|+2.88|+9.38|−0.36|

GOAL 上，是否包含种子 41 会改变 RA 的 ΔAUC 符号。OBJECT 上 K-Center 也有同类现象。因此不把两种子梯度当成三种子 AUC 差异的机制证据。

- Random 和 K-Center 直接核对已验收的检查点与该行每个种子的正式结果。
- RA 对应 10 月历史 CADL 的 C 组。12 月的复验在种子 41 与历史不同，未以复验的整组均值替换原表。对候选模型按历史五字段格式在内存中重新序列化，逐个比对原实验的完整检查点 SHA-256。只保留原摘要一致的参数。无需训练，也没有将模型另存到磁盘。
- 对每个起点，另核对有效历史窗口的编号、所属任务和文件摘要，校验当前任务的特征文件、有效下一动作标签、采样次序和 EX 尺度。OBJECT 41 的 T7、T8、T9 均未通过权重和输入文件一致性检查。GOAL 41 的输入可对应，但 T8、T9 的起始权重不一致。全部 18 个位置的处置见 [coverage.csv](coverage.csv)。

## 3. 固定权重与敏感性检查

下表为种子 42、43 学习前的冲突率，单位为 %。各自权重会反映先前训练轨迹。固定权重时，依次对三份 EX 模型代入三种不同的原历史清单，采用同一套件、种子、阶段全部有效旧候选动作的统一尺度，先在同一模型下配对。T7 起点三种权重相同，仅计算一次。

|套件|条件|Random|K-Center|RA-Coreset|RA − Random（百分点）|
|---|---|---:|---:|---:|---:|
|OBJECT|原权重与原尺度|44.16|45.65|45.34|+1.18|
|OBJECT|固定权重与尺度|45.26|47.30|46.86|+1.61|
|OBJECT|同上，且有效旧行数相等|43.45|47.30|46.87|+3.43|
|GOAL|原权重与原尺度|50.20|52.03|55.16|+4.95|
|GOAL|固定权重与尺度|51.25|52.52|52.54|+1.29|
|GOAL|同上，且有效旧行数相等|51.03|53.41|52.80|+1.77|

排除接近零的轻微负值后，按 Random、K-Center、RA 的顺序，余弦低于 −0.05 的比例在 OBJECT 为 8.52%、10.47%、9.74%，在 GOAL 为 3.95%、4.89%、5.00%。该阈值仅作敏感性分析。负号不表示两个损失项相加后沿新任务梯度的投影反转。按原系数加权，两个完整种子中 EX 的最大反向投影是新任务项的 0.18%。实际训练还涉及历史 BC、IFA、梯度裁剪和 AdamW，无法据此量化长期效果。

## 4. 可用于论文的简短表述

We compared gradients of execution supervision on replayed demonstrations with those of behavioral cloning on current-task demonstrations at frozen pre-task checkpoints. Across the two seeds with verified checkpoints and inputs for all three transitions, negative cosine similarities occurred in 44.16%, 45.65%, and 45.34% of paired minibatches on LIBERO-OBJECT and 50.20%, 52.03%, and 55.16% on LIBERO-GOAL for Random, K-Center, and RA-Coreset, respectively, with equal weighting across tasks and seeds. These snapshots provide no evidence of a consistent reduction in conflict with RA-Coreset. Incomplete coverage of the third seed precludes attributing the three-seed performance gains to this mechanism.

## 5. 复算

在本目录用 Python 标准库依次运行 `python -B recompute.py --check` 和 `python -B verify_values.py`。两条命令均只读。详细定义和证据来源见 [PROTOCOL.md](PROTOCOL.md)。[主表](summary.csv) · [逐种子](seeds.csv) · [逐位置](cells.csv) · [同批符号变化](discordance.csv) · [差值](contrasts.csv) · [对照](controls.csv) · [闭环来源](table_iii.csv)。
