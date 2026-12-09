"""Build the paired B1 clean-state report from the signed-off evaluation evidence."""
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def render(root, baseline):
    verdict=read(root/"final_audit.json")
    smoke=read(root/"smoke.json")
    a,b=[read(folder/"test_results.json") for folder in (baseline,root)]
    tests=[a,b]
    pairs=[]
    for title,key,unit in [
        ("测试接近误差","approach_mm","mm"),
        ("测试全程误差","endpoint_mm","mm"),
        ("测试全程旋转误差","rotation_deg","°"),
    ]:
        pairs.append((title,*[f"{v['summary'][key]:.2f} {unit}" for v in tests]))
    for title,key in [
        ("腕图变化后正确纠偏","toward_gt1"),
        ("腕图变化后反向纠偏","away_gt1"),
        ("腕图变化后横向变化 ≤1 mm","within_1"),
    ]:
        pairs.append((title,*[f"{v['wrist_swap'][key]}/{v['wrist_swap']['n']}" for v in tests]))
    for title,phase in [("闭爪时序 ±8 帧","close"),("松爪时序 ±8 帧","release")]:
        metrics=[v["summary"]["timing3"][phase] for v in tests]
        pairs.append((title,*[f"{m['hit_within8']}/{m['scored']}，另有 {m['expert']-m['scored']} 条缺有效覆盖" for m in metrics]))
    table="\n".join("| "+" | ".join(row)+" |" for row in pairs)
    epoch=verdict["selected_epoch"]
    h=verdict["checkpoint_sha256"]
    n=verdict["cache_files_verified"]
    samples="、".join(f"{c:,}" for c in verdict["sampling"]["counts"])
    return f"""# B1 在原 D25 训练集上恢复实测本体状态

在 rlmi 完成 50 轮、16,050 次更新，按验证集选择第 {epoch} 轮 EMA。训练直接复用 D25 那 50 条示范，密集摆位、多摆位、纠偏依次为 20、17、13 条，验证和测试各 8 条。复算了 {n} 个共享缓存文件的哈希、相对动作标签以及每轮的采样顺序。三组实际采样窗口数依次为 {samples}，与 D25 逐轮一致。

## 状态恢复口径

沿用 C 组的输入方式，将同步实测的六轴关节角和夹爪实际开度归一化后送入网络。沿用 D25 的双路各 8 帧、相对末端动作、连续夹爪监督、零 ODE 积分初值和训练预算。数值输入采用原始实测反馈，初始化仍使用固定种子的 ImageNet 权重与随机初始化参数。

32 窗小批次烟测表明，固定画面并单独改变六轴反馈和夹爪开度时，两者都能改变预测。单独扰动上一条目标的最大输出变化为 {smoke['prior_max_change']:.3f}，CUDA Graph 与普通前向的最大输出差为 {smoke['graph_max_difference']:.3f}。[烟测](smoke.json) · [数据与训练核验](final_audit.json)

## 同一固定测试集的两版结果

| 指标 | 原 D25 | 恢复本体状态 C{epoch:02d} |
|---|---:|---:|
{table}

每个有效窗口比较第 8 步预测末端与专家指令，先按示范取均值，再取示范间中位数。腕图评估固定接收样本的本体状态和俯视图，替换同阶段的连续八帧腕图。按木块相对夹口的位移判断应纠偏方向，横向预测变化超过 1 mm 时记为同向或反向。松爪和闭爪时序通过 50 mm 阈值和连续 3 帧定义。所有指标来自离线回放。

训练目录为 `offline_diagnostics/b1_d_train50_state_20261209`。选定权重相对路径为 `C/ema_{epoch:03d}.pt`，SHA-256 为 `{h}`。两份原训练的入选权重及测试记录哈希已回查。

[新模型验证选模](validation_scores.json) · [新模型逐条测试](test_results.json) · [原 D25 测试](../piper_b1_train50_d_20261209/test_results.json)

在本目录运行 `python verify_report.py . ../piper_b1_train50_d_20261209` 可复核公开证据。现场权重和图像保存在 rlmi。
"""


if __name__=="__main__":
    import sys
    root,base=map(Path,sys.argv[1:3])
    (root/"README.md").write_bytes(render(root,base).encode("utf8"))
