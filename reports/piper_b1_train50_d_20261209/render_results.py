"""Render the B1 D audit from run receipts and held-out episode outcomes."""
from pathlib import Path
import json
import sys

GROUPS=('密集摆位','多摆位','纠偏')

def format_number(v, digits=2):
    return '—' if v is None else f'{v:.{digits}f}'

def direction(r):
    return f"{r['toward_gt1']} / {r['away_gt1']} / {r['within_1']}"

def event(t):
    if t['status']=='timed':
        return f"{t['offset_ms']:+.0f}"
    return {'reference_not_covered':'参考时刻覆盖不足','no_expert_event':'专家事件缺失','no_predicted_event':'未预测到'}[t['status']]

def render(root):
    root=Path(root)
    read=lambda name:json.loads((root/name).read_bytes())
    test=read('test_results.json');sm=test['summary'];lock=test['locked']
    val=next(r for r in read('validation_scores.json') if r['epoch']==lock['epoch'])
    totals=read('sampling_totals.json');timing=sm['timing3']
    final=read('final_audit.json')
    correction=[r for r in test['outcomes'] if r['group']=='纠偏']
    covered=[r for r in correction if r.get('recovery',{}).get('n',0)]
    conclusion=[]
    if len(covered)==1:
        case=covered[0]
        d=case['recovery']
        conclusion.append(f"两条留出纠偏示范中，倒序第 {case['reverse_rank']} 条出现可量化的折返。模型有 {d['toward_gt1']}/{d['n']} 个窗口预测朝向抓取点，沿回拉方向的位移中位数为 {d['signed_median_mm']:.2f} mm，同期专家为 {d['median_expert_projection_mm']:.2f} mm。另一条没有满足折返定义的窗口。")
    conclusion.append(f"闭爪在 {timing['close']['hit_within8']}/{timing['close']['expert']} 条上与示范相差不超过 8 帧。松爪有 {timing['release']['hit_within8']} 条落在同一误差范围内，{timing['release']['statuses'].get('no_predicted_event',0)} 条缺少持续松爪预测，{timing['release']['statuses'].get('reference_not_covered',0)} 条在示范松爪时刻的有效窗口覆盖不足。")
    text=[f"# B1 D 组训练与留出测试", '',
          f"训练完成 50 轮、16,050 次更新。验证集从每 5 轮保存的 10 份 EMA 中选出 D{lock['epoch']}。独立验收于 {final['finished_verification']} 完成。",
          '',*conclusion,
          '',"## 数据和实际采样", '',
          '| 分组 | 训练示范 | 验证 / 测试示范 | 实际窗口采样次数 | 占比 |','|---|---:|---:|---:|---:|']
    for j,(g,n) in enumerate(zip(GROUPS,[20,17,13])):
        he=2 if g=='纠偏' else 3
        text.append(f"| {g} | {n} | {he} / {he} | {totals['counts'][j]:,} | {totals['actual_percent'][j]:.2f}% |")
    text+=['',f"分母为实际参与更新的 {totals['slots']:,} 个窗口，重复取样逐次计数。每轮 320 批各 32 个窗口及一批 3 个窗口。普通窗、真实起步及连续中段沿用 I1 D 的采样流程。每轮的批次数、按示范统计的次数及顺序哈希均已交叉核对。", '',
           '训练集 11,063 帧，共 9,225 个普通窗口和 12 个真实起步窗口。两路相机各输入连续 8 帧，模型输出未来 8 步工具相对平移、旋转与连续夹爪开度。D 组的数值观测和积分起点恒为零。相对动作尺度仅从训练示范计算。验证集 1,744 帧、测试集 1,634 帧。三组互不重叠。', '',
           '## 验证选模与测试误差','',
           '| 指标 | 选中轮次的验证集 | 锁定后的测试集 |','|---|---:|---:|']
    for key,label in [('approach_mm','抓取接近阶段末端位置误差（mm）'),('endpoint_mm','全程末端位置误差（mm）'),('rotation_deg','全程末端旋转误差（°）')]:
        text.append(f"| {label} | {val[key]:.2f} | {sm[key]:.2f} |")
    text+=['','每个窗口按第 8 步目标与同步专家目标比较。先对每条示范求平均，再取示范间中位数。接近阶段按专家首次持续闭爪之前的窗口计分。验证时依次按接近误差、全程误差、旋转误差、较早轮次选取。', '',
           '## 离线纠偏方向','',
           '| 测试分组 | 示范数 | 接近误差（mm） | 实际折返窗（朝向 / 背离 / ≤1 mm） | 腕图可见偏位窗（朝向 / 背离 / ≤1 mm） |',
           '|---|---:|---:|---|---|']
    for g in GROUPS:
        v=test['groups'][g]
        text.append(f"| {g} | {v['episodes']} | {format_number(v['approach_mm'])} | {direction(v['recovery'])} | {direction(v['visible_direction'])} |")
    w=test['wrist_swap']
    text+=['','方向依次为朝向、背离、变化小于等于 1 mm 的窗口数。真实折返窗口依据原记录的成功闭爪点筛选，要求闭爪前出现至少 5 mm 的水平远离，实际末端随后 8 步向闭爪点接近至少 2 mm，且专家目标向该方向投影大于 1 mm。可见偏位窗口以木块相对夹口偏差至少 5 像素且专家沿腕图横轴同向移动为条件。投影使用原工具模型和腕图方向。', '',
           f"另以同期八帧腕图互换检验视觉响应，共 {w['pairs']} 对，其中 {w['n']} 对满足可见性和偏差条件。朝向、背离和变化小于等于 1 mm 的计数分别为 {direction(w)}。窗口有重叠，互换腕图也会改变背景与夹指外观。真实闭环抓取成功率仍需实测。",'',
           '## 闭爪与松爪时序','','| 事件 | 可评分 / 专家有事件 | 相差不超过 8 帧 | 有符号中位延迟 | 绝对中位偏差 |','|---|---:|---:|---:|---:|']
    for k,lab in [('close','闭爪'),('release','松爪')]:
        v=timing[k];text.append(f"| {lab} | {v['scored']} / {v['expert']} | {v['hit_within8']} | {format_number(v['median_signed_ms'],1)} ms | {format_number(v['median_abs_ms'],1)} ms |")
    text+=['',f"用 50 mm 分界、3 个连续有效帧确认事件。采用实际时间戳，正数表示晚于示范。按可用的非重叠动作块还原开度序列，覆盖 {sm['timing_covered']:,}/{sm['frames']:,} 帧。可查验搬运阶段的 {timing['carry_scored']} 条中，有 {timing['early_carry_open']} 条出现连续至少三帧提前张开。", '',
           '| 成功倒序号 | 类型 | 闭爪时差（ms） | 松爪时差（ms） | 折返窗口方向 |','|---:|---|---:|---:|---|']
    for r in test['outcomes']:
        e=r['timing']['3']['phases']
        text.append(f"| {r['reverse_rank']} | {r['group']} | {event(e['close'])} | {event(e['release'])} | {direction(r['recovery']) if 'recovery' in r else '未评分'} |")
    text+=['','### 两条纠偏示范的回拉幅度','','下表比较模型和专家在相同折返窗口内沿回拉方向的投影中位数。最后一列统计模型第八步预测位置在水平面内确实更接近专家闭爪点的窗口数。','',
           '| 成功倒序号 | 折返窗 | 模型（mm） | 专家（mm） | 第八步更接近 |','|---:|---:|---:|---:|---:|']
    for r in test['outcomes']:
        if r['group']=='纠偏' and 'recovery' in r:
            d=r['recovery']
            text.append(f"| {r['reverse_rank']} | {d['n']} | {format_number(d['signed_median_mm'])} | {format_number(d['median_expert_projection_mm'])} | {d['endpoint_closer']} |")
    text+=['','## 权重与复核','',
           f"rlmi 数据盘上的实验目录为 ZPWang/piper_clean_20261113_150949/offline_diagnostics/b1_d_train50_20261209。选中权重为 {final['selected_relative_path']}，SHA-256 为 {lock['weight']}。原始录制摘要与同步文件、原审核清单、原策略台 6 个模型的指纹及已有实验的模型文件属性已回查。",'',
           '[固定示范清单](fixed_split.json) · [烟测及数据准备](preparation.md) · [实际采样计数](sampling_totals.json) · [十份验证成绩](validation_scores.json) · [逐条测试结果](test_results.json) · [最终复核](final_audit.json)']
    (root/'README.md').write_bytes(('\n'.join(text)+'\n').encode())

if __name__=='__main__':render(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
