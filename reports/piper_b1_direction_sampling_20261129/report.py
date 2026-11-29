"""Verify and publish derived B1 outcomes without copying source footage or checkpoints."""
from collections import Counter
from pathlib import Path
import sys

from evaluate import aggregate, pack_stats
from sampling import DIRECTIONS, read, write

LABEL = dict(left="左", right="右", near="近", far="远")
HERE = Path(__file__).resolve().parent


def coverage_audit(coverage):
    episodes = coverage["episodes"].values()
    assert len(episodes) == 50 and sum(e["trajectory_frames"] for e in episodes) == 9731
    for direction in DIRECTIONS:
        summary = coverage["by_direction"][direction]
        for key, suffix in [("correction_windows", ""), ("nonoverlapping_correction_windows", "_nonoverlapping")]:
            counts = [e[key].get(direction, 0) for e in episodes]
            assert sum(c > 0 for c in counts) == summary["episodes"+suffix]
            assert sum(counts) == summary["windows"+suffix]
    assert sum(e["windows"] for e in coverage["by_direction"].values()) == coverage["baseline_correction_draws"]
    assert coverage["baseline_correction_draws"] * 2 == coverage["candidate_correction_draws"]


def training_audit(coverage, draws, epochs, original):
    assert len(epochs) == len(original) == len(draws) == 50
    for i, (a,b) in enumerate(zip(epochs,original),1):
        assert {a["epoch"],b["epoch"]} == {i}
        assert {a["global_step"],b["global_step"]} == {305*i}
        assert {a["samples"],b["samples"]} == {9731}
        assert draws[str(i)] == dict(draws=9731,correction=coverage["candidate_correction_draws"],
                                     descent=coverage["descent_draws_unchanged"])
    return dict(
        complete_epochs=len(epochs),optimizer_updates=epochs[-1]["global_step"],samples_per_epoch=epochs[-1]["samples"],
        correction_draws_per_epoch=dict(original=coverage["baseline_correction_draws"],
                                        resampled=coverage["candidate_correction_draws"]),
        descent_draws_per_epoch=coverage["descent_draws_unchanged"],
        original_seconds=round(sum(r["seconds"] for r in original),2),
        resampled_seconds=round(sum(r["seconds"] for r in epochs),2),
        resampled_draws=draws,
    )


def outcomes(doc):
    windows, swaps = doc["windows"], doc["pairs"]
    per = {}
    for item in windows:
        ep = item["episode"]
        old = per.setdefault(ep,dict(group=item["group"],correct=Counter(),descend=Counter()))
        assert old["group"] == item["group"]
        old[item["phase"]][item["direction"]] += 1
    result = {}
    for ep in set(per).union(r["recipient"] for r in swaps):
        cases = [r for r in windows if r["episode"] == ep]
        conditions = {d:pack_stats([r for r in cases if r["phase"]=="correct" and r["direction"]==d],"correct")
                      for d in DIRECTIONS if per.get(ep,{}).get("correct",{}).get(d)}
        result[ep] = dict(
            group=cases[0]["group"] if cases else "regression", correction=conditions,
            descent=pack_stats([r for r in cases if r["phase"]=="descend"],"descend"),
            placement_swaps=[{k:r[k] for k in ("donor","view","direction","original","resampled")}
                             for r in swaps if r["recipient"]==ep],
        )
    return dict(sorted(result.items()))


def fmt(v):
    return f"{v:+.2f}" if v is not None else "—"


def render(coverage, proof, metrics):
    parts = [
        "# B1 纠偏窗口采样对照",
        "",
        "夹爪二值化采用开／合分类。专家目标从张开转入夹持或反向转回张开时以开合斜坡起点标记切换。"
        "本轮的训练对照只改变纠偏窗口的抽样，夹爪二值分类的细节见 [实验协议](protocol.md)。",
        "",
        "## 训练覆盖",
        "",
        "| 方向 | 独立示范 | 合格滑窗 | 互不重叠窗 | 滑窗中专家目标沿反馈位移投影非正 |",
        "|---|---:|---:|---:|---:|",
    ]
    for d in DIRECTIONS:
        c = coverage["by_direction"][d]
        parts.append(f"| {LABEL[d]} | {c['episodes']} | {c['windows']} | {c['windows_nonoverlapping']} | {c['command_nonpositive']} |")
    n = coverage["rows_per_epoch"]
    a,b = coverage["baseline_correction_draws"],coverage["candidate_correction_draws"]
    parts += [
        "",
        f"50 条示范中，{coverage['episodes_with_correction']} 条含至少一个合格窗口。一条示范可以覆盖多个方向。"
        f"每轮维持 {n:,} 次抽样，纠偏从 {a:,} 次（{a/n:.1%}）增至 {b:,} 次（{b/n:.1%}），"
        f"另保留 {coverage['descent_draws_unchanged']} 个已对准下降窗各一次。"
        f"原版和采样版各完成 {proof['complete_epochs']} 轮和 {proof['optimizer_updates']:,} 次优化器更新。",
        "",
    ]
    for group,label in [("regression","原 16 对摆位"),("archive","跨批次 20 条"),("all","两组合计")]:
        g = metrics["groups"][group]
        parts += [
            f"## {label}",
            "",
            "| 方向 | 纠偏窗 | 专家／原版／采样版投影（mm） | 原版／采样版反向 | 原版／采样版距离缩短（mm） |",
            "|---|---:|---:|---:|---:|",
        ]
        for d,s in [*g["correction_by_direction"].items(),("all",g["correction_total"])]:
            exp,base,trial = (s["versions"][k] for k in ("expert","original","resampled"))
            parts.append(
                f"| {LABEL.get(d,'全部')} | {s['windows']} | "
                + " ／ ".join(fmt(v['signed_median_mm']) for v in (exp,base,trial))
                + f" | {base['reversed']} ／ {trial['reversed']} | "
                + " ／ ".join(fmt(v['distance_reduction_median_mm']) for v in (base,trial)) + " |"
            )
        desc=g["descent"]
        e,a,b = (desc["versions"][k] for k in ("expert","original","resampled"))
        parts += [
            "",
            f"专家已对准、主要下降的 {desc['windows']} 窗，专家／原版／采样版八步 ΔZ 中位数分别为 "
            f"{fmt(e['dz_median_mm'])} ／ {fmt(a['dz_median_mm'])} ／ {fmt(b['dz_median_mm'])} mm。"
            f"原版／采样版上抬 {a['upward']} ／ {b['upward']} 次，持平 {a['level']} ／ {b['level']} 次。",
            "",
        ]
    parts += [
        "## 原 16 对摆位的换图对照",
        "",
        "| 换入另一个摆位的画面 | 八步位移投影中位数，原版／采样版（mm） | 平均朝正确方向超过 1 mm 的配对 | 平均反向超过 1 mm 的配对 |",
        "|---|---:|---:|---:|",
    ]
    for view,label in [("overhead","仅俯视"),("both","俯视和腕部")]:
        v=metrics["placement_swaps"][view]["all"]["versions"]
        a,b=v["original"],v["resampled"]
        parts.append(
            f"| {label} | {fmt(a['median_mm'])} ／ {fmt(b['median_mm'])} | "
            f"{a['pair_toward_over_1mm']} ／ {b['pair_toward_over_1mm']} | "
            f"{a['pair_away_over_1mm']} ／ {b['pair_away_over_1mm']} |"
        )
    parts += [
        "",
        "横向投影沿专家实际位移方向，负值计为反向。距离缩短量是相对专家抓取接触点的平面距离变化。"
        "所有历史窗均用档案原图、实测反馈和专家上一条目标预测，采用原执行台零偏移的原始八步模型输出。"
        f"复算原版相对历史留档的最大端点差为 {metrics['parity_max_mm']:.6f} mm。"
        "换图对照分别交换每对的两个方向，固定接收侧的反馈和上一目标，配对是否达标以两个方向的平均为准。"
        "这些数值来自离线预测和运动学换算。",
        "",
    ]
    return "\n".join(parts)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=True)
    coverage=read(HERE/"coverage.json")
    coverage_audit(coverage)
    proof=training_audit(coverage,read(HERE/"draws.json"),read(HERE/"epochs.json"),read(HERE/"original_epochs.json"))
    windows=read(HERE/"window_metrics_private.json")
    metrics=read(HERE/"metrics.json")
    assert aggregate(windows)==metrics
    assert metrics["identity"]["index_sha256"] == coverage["index_sha256"]
    write(dest/"training_receipt.json",proof)
    write(dest/"episode_outcomes.json",outcomes(windows))
    (dest/"README.md").write_text(render(coverage,proof,metrics),encoding="utf-8")
