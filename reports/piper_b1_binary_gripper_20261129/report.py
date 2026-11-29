"""Recompute the offline replay metrics from episode outcomes and format the report."""
import ast
import json
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def scoring(path):
    tree=ast.parse(path.read_text(encoding="utf8"))
    nodes = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("summary","distribution")]
    assert len(nodes)==2
    mod=ast.Module(body=nodes,type_ignores=[])
    scope={"np":np,"TOLERANCE":8}
    exec(compile(mod,str(path),"exec"),scope)
    return scope["summary"]


def format_num(value):
    return "—" if value is None else f"{value:+g}"


def median(d):
    return format_num(d["median"]) if d else "—"


def report(proof, metrics, carry):
    lines=[
        "# B1 夹爪二值分类头离线回放", "",
        "分类头预测未来八步的夹爪状态。0 为张开，1 为夹持。原始 ODE 的相机编码器、条件网络、状态归一化和六轴策略使用归档权重。"
        "分类头输入 512 维冻结视觉条件和八帧归一化反馈，经过一层 128 维隐藏层输出八个 logits，使用带掩码的二元交叉熵。",
        "",
        "专家目标连续三帧大于 55 mm 确认张开，连续三帧至多 49 mm 确认夹持。"
        "以确认前最近一次持续偏离平台的动作起点做标签，在斜坡与稳定段之间找到长停顿时，重新从后一次持续开合开始。"
        "模糊转换帧和跨采集间断的预测槽不进入夹爪损失。", "",
        f"原 50 条共 {proof['window_count']:,} 个训练窗、{proof['supervision_slots']:,} 个有效八步标签槽。"
        f"单独更新 {proof['weights_trained']:,} 个参数，共 {proof['steps']:,} 次更新。"
        f"训练示范内有 {sum(r['close'] is not None for r in proof['labels'].values())} 条可确认收爪起点、"
        f"{sum(r['release'] is not None for r in proof['labels'].values())} 条可确认释放起点。", "",
        "历史开度模型和二值头共用原版三票确认与 B1Placement。二值头达到开爪确认时只给出许可，释放同时需要经过原版搬运和放置条件。"
        "六轴与 STOP 代码指纹经核对，实机回放使用原日志允许下发的帧，截止于原 STOP 请求。", "",
        "## 收爪", "",
        "| 数据 | 可计时 | 版本 | 收爪意图偏移中位数（帧） | 门控后收爪偏移中位数（帧） | 提前超过 8 帧 | ±8 帧内 | 晚于 8 帧 | 未收 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    cohorts=[("train","训练内 50 条"),("regression","同批未入训 32 条"),("archive","跨批次 20 条"),("heldout","未入训合计")]
    for key,label in cohorts:
        row=metrics["groups"][key]
        for v,name in (("original","原版"),("binary","二值头")):
            x=row[v]["close"]
            lines.append(f"| {label} | {row['close_truth']} | {name} | {median(row[v]['intent']['offset_frames'])} | "
                         f"{median(x['offset_frames'])} | {x['early']} | {x['within']} | {x['late']} | {x['absent']} |")
    lines+=["","偏移以专家开度指令开始收紧为 0，正值为晚。在两种方法都给出目标的示范上，二值头相对原版的配对变化如下。","",
            "| 数据 | 收爪意图配对数／中位变化（帧） | 门控后收爪配对数／中位变化（帧） |","|---|---:|---:|"]
    for key,label in cohorts:
        d=metrics["groups"][key]["paired_difference_frames"]
        cols=[f"{d[k]['n']} ／ {median(d[k])}" if d[k] else "—" for k in ("intent","close")]
        lines.append(f"| {label} | {cols[0]} | {cols[1]} |")
    lines+=["","## 搬运中提前张开","",
            "| 数据 | 专家释放可计时 | 二值头在专家发出夹持目标至释放期间发出开爪意图（任意提前／提前超过 8 帧） | 原版／二值头虚拟进入搬运 | 原版／二值头虚拟释放早于专家 | 原版／二值头允许释放 |",
            "|---|---:|---:|---:|---:|---:|"]
    for key,label in cohorts:
        row=metrics["groups"][key]
        x=row["binary_open_during_expert_carry"]
        a,b=(row[v]["release"] for v in ("original","binary"))
        lines.append(f"| {label} | {row['release_truth']} | {x['any_earlier']} ／ {x['early_over_8']} / {x['episodes']} | "
                     f"{a['among_reached_carry']} ／ {b['among_reached_carry']} | {a['any_earlier']} ／ {b['any_earlier']} | "
                     f"{row['release_truth']-a['absent']} ／ {row['release_truth']-b['absent']} |")
    lines+=["","再用专家反馈确认搬运起点。实测开度连续三帧至多 49 mm，之后夹口沿 Z 抬升至少 15 mm，计入已抬起且尚未开始释放的区间。","",
            "| 数据 | 有已抬起区间 | 开爪意图早于专家 | 提前超过 8 帧 | 提前者偏移中位数（帧） |",
            "|---|---:|---:|---:|---:|"]
    for key,label in cohorts:
        part=carry["groups"][key]
        lines.append(f"| {label} | {part['eligible']} | {part['early']} | {part['early_over_8']} | {median(part['offsets'])} |")
    lines+=["","## 三轮实机原始日志回放","",
            "| 会话 | 已下发帧 | 连续对准最多帧数 | 原版／二值头首次收爪意图帧 | 原版／二值头闭合帧 | 原版／二值头释放帧 |",
            "|---|---:|---:|---:|---:|---:|"]
    for name,row in metrics["field"].items():
        a,b=row["original"],row["binary"]
        val=lambda x: "—" if x is None else str(x)
        cells=[" ／ ".join(val(x[k]) for x in (a,b)) for k in ("intent","close","release")]
        lines.append(f"| {name.split('_')[1]} | {row['frames']} | {row['longest_aligned']} | "+" | ".join(cells)+" |")
    lines+=["",
            "实机表中的帧索引从第一帧已下发目标开始计为 0。日志中没有成功抓取真值，不能把它当作示范收爪误差或搬运测试。"
            "示范表中的物理路径和开度反馈来自专家原轨迹，候选闭合和松开是虚拟命令。"
            "保留 STOP 的含义是沿用归档截止条件和现有代码，没有模拟发送或触发物理 STOP。",
            "",
            "原版用旧的 55 mm 穿越时点复算仍为 40/48 条在 ±8 帧内。本轮主表以收紧斜坡起点计时。"
            "原版在搬运中由放置门控决定开爪，单独的二值开爪意图只对候选模型统计。",
            ""]
    return "\n".join(lines)


def run(dest):
    proof=read(HERE/"training.json")
    metrics=read(HERE/"metrics.json")
    fields=read(HERE/"field.json")
    assert len(proof["labels"])==50 and proof["arm_checkpoint"]==metrics["arm_sha256"]
    assert len(proof["history"])==proof["epochs"]==30 and proof["steps"]>0
    assert metrics["head_sha256"]==proof["head_sha256"]
    assert metrics["field"]==fields and len(fields)==3
    guards=read(HERE/"guard_proof.json")
    assert guards["field"]==fields and all(guards["cases"].values())
    assert metrics["prior_close_window_55"]==[40,48]
    evaluate=scoring(HERE/"grip_replay.py")
    audits={}
    for group,n in (("train",50),("regression",32),("archive",20)):
        episodes=read(HERE/f"replay_{group}.json")
        assert len(episodes)==n
        assert evaluate(list(episodes.values()))==metrics["groups"][group]
        audits[group]=episodes
    assert not set(audits["train"]) & (set(audits["regression"]) | set(audits["archive"]))
    assert evaluate(list(audits["regression"].values())+list(audits["archive"].values()))==metrics["groups"]["heldout"]
    carry=read(HERE/"carry.json")
    carries=carry["outcomes"]
    for group in audits:
        assert set(carries[group])==set(audits[group])
        for ep,row in carries[group].items():
            assert row["expert_release"]==audits[group][ep]["release"]
    for group,rows in [*carries.items(),("heldout",{**carries["regression"],**carries["archive"]})]:
        eligible=[r for r in rows.values() if r["eligible_frames"]]
        offsets=[r["first_open"]-r["expert_release"] for r in eligible if r["first_open"] is not None]
        d=carry["groups"][group]
        assert (d["episodes"],d["eligible"],d["early"],d["early_over_8"]) == (
            len(rows),len(eligible),len(offsets),sum(v < -8 for v in offsets))
        assert d["offsets"] is None if not offsets else (
            d["offsets"]["median"],d["offsets"]["minimum"],d["offsets"]["maximum"]) == (
            float(np.median(offsets)),min(offsets),max(offsets))
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"outcomes.json").write_text(json.dumps(audits,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    (dest/"README.md").write_text(report(proof,metrics,carry),encoding="utf8",newline="\n")
    print("Summaries independently recomputed")


if __name__=="__main__":
    run(Path(sys.argv[1]))
