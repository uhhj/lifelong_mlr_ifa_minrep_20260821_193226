"""Public offline checks and paired descriptive uncertainty from episode summaries."""
import json
import math
from pathlib import Path
import numpy as np

from score import scores

HERE = Path(__file__).resolve().parent
EPOCHS = ['70','79','85','91','97','100']
TASKS = ['B1','I1','B3']
NAMES = dict(B1='B1 左侧蓝碟', I1='I1 中间粉碟', B3='B3 拉开抽屉', all='三项合计')
read = lambda name: json.loads((HERE/name).read_bytes())


def compare(rebuilt, source):
    if isinstance(rebuilt,dict):
        for k,v in rebuilt.items():
            compare(v,source[k])
    elif isinstance(rebuilt,list):
        assert np.allclose(rebuilt,source,atol=1.e-8,rtol=1.e-8)
    elif isinstance(rebuilt,float):
        assert math.isclose(rebuilt,source,rel_tol=1.e-8,abs_tol=1.e-8)
    else:
        assert rebuilt==source


def replay(d):
    ref=None
    for key in ['0']+EPOCHS:
        runs=d['episode_scores'][key]
        assert len(runs)==24
        z=[(r['task'],r['time'],r['n'],r['valid'],
            [(e['ref_row'],e['direction'])for e in r['events']]) for r in runs]
        if ref is None:
            ref=z
        assert ref==z
        for r in runs:
            found=[e for e in r['events'] if e['delta_ms'] is not None]
            assert len(r['extra'])+len(found)==r['n_pred']
            assert all(abs(e['delta_ms'])<=500 for e in found)
            assert len(set(e['pred_row'] for e in found))==len(found)
            assert all(e['pred_row']<f['pred_row'] for e,f in zip(found,found[1:]))
        for task in TASKS+['all']:
            rows=[r for r in runs if task=='all' or r['task']==task]
            assert len(rows)==(24 if task=='all' else 8)
            val=scores(rows)
            compare(val,d['metrics'][key][task])
            if task=='all':
                assert val['n']==4392 and val['valid']==4293
                assert val['close']['n']==22 and val['open']['n']==25
    assert max(d['fp64_max_error'].values())<.01


def paired(d):
    # Same episode resample for all checkpoints, preserving each task's eight slots.
    rng=np.random.default_rng(20261216)
    B=20000
    episodes=d['episode_scores']
    coords=np.hstack([rng.choice([i for i,r in enumerate(episodes['70']) if r['task']==k],
                                  (B,8),replace=True) for k in TASKS])
    fields=['nll','mae_deg','on_time_pp','unmatched_predictions_per_episode']
    def data(key):
        rows=episodes[key]
        return np.array([[v['nll_sum'],np.sum(v['axis_abs_sum'])/6,
                          100*sum(e['delta_ms'] is not None and abs(e['delta_ms'])<=100 for e in v['events']),
                          len(v['extra'])]for v in rows],dtype=float)
    denom=np.array([[v['n'],v['n'],len(v['events']),1]for v in episodes['70']],dtype=float)
    denomboot=denom[coords].sum(1)
    results={}
    for k in EPOCHS[1:]:
        diff=data(k)-data('70')
        delta=diff.sum(0)/denom.sum(0)
        low,high=np.percentile(diff[coords].sum(1)/denomboot,[2.5,97.5],axis=0)
        results[k]={m:[float(delta[j]),float(low[j]),float(high[j])] for j,m in enumerate(fields)}
        results[k]['higher_nll_demos']=int((diff[:,0]>0).sum())
        results[k]['higher_mae_demos']=int((diff[:,1]>0).sum())
    return results


def detail(d):
    out=['# 分任务验证结果','',
         '按每项任务各 8 条示范复算。时间差为预测切换时刻减示教指令切换时刻，正数表示晚。'
         '命中数以所有参考事件为分母。绝对时间误差和有符号平均偏差只统计在 ±500 ms 内一对一匹配的事件。'
         '无匹配预测包含超时的切换。','']
    for task in ['all']+TASKS:
        rows=[('仅反馈' if k=='0' else k, d['metrics'][k][task]) for k in ['0']+EPOCHS]
        a=rows[0][1]
        out+=[f"## {NAMES[task]}","",
              f"共 {a['n']:,} 个窗口，其中 {a['valid']:,} 个夹爪标签有效。闭爪 {a['close']['n']} 次，松爪 {a['open']['n']} 次。",
              '', '|轮次|验证 NLL ↓|六轴 MAE ° ↓|六轴 RMSE ° ↓|开度 MAE mm ↓|开合一致率 ↑|±100 ms 内 ↑|±200 ms 内 ↑|未配对参考 ↓|未配对预测 ↓|整条达标 ↑|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k,a in rows:
            nll=f"{a['nll']:.4f}" if a['nll'] is not None else '—'
            t=a['total']
            out.append(f"|{k}|{nll}|{a['mae']:.4f}|{a['rmse']:.4f}|{a['grip_mae']:.2f}|"
                       f"{a['state_accuracy']:.2f}%|{t['hit100']}/{t['n']}|{t['hit200']}/{t['n']}|"
                       f"{t['miss']}|{a['excess']}|{a['all_within_100_and_no_extra']}/{a['episodes']}|")
        out+=['','整条达标要求起始开合一致，所有切换在 ±100 ms 内，且无额外切换。仅衡量指令时序。','',
              '|轮次|闭爪匹配|闭爪偏差 ms|闭爪绝对误差 ms|松爪匹配|松爪偏差 ms|松爪绝对误差 ms|',
              '|---|---:|---:|---:|---:|---:|---:|']
        for k,a in rows:
            fmt=lambda x:'—' if x is None else f'{x:.1f}'
            cc,oo=a['close'],a['open']
            out.append(f"|{k}|{cc['found']}/{cc['n']}|{fmt(cc['bias_ms'])}|{fmt(cc['mae_ms'])}|"
                       f"{oo['found']}/{oo['n']}|{fmt(oo['bias_ms'])}|{fmt(oo['mae_ms'])}|")
        out+=['','各关节 MAE 单位为度。混合均值一列是将五个分量按权重平均后的六轴 MAE，用于复核动作读出方式的影响。','',
              '|轮次|J1|J2|J3|J4|J5|J6|混合均值|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for k,a in rows:
            out.append('|'+k+'|'+'|'.join(f'{v:.4f}' for v in a['axes']+[a['expectation_mae']])+'|')
        out+=['','|轮次|六轴边缘 NLL|全动作 NLL 中位数|全动作 NLL 第 99 百分位|六轴 90% 区间覆盖率|六轴平均预测标准差 °|',
              '|---|---:|---:|---:|---:|---:|']
        for k,a in rows[1:]:
            out.append(f"|{k}|{a['arm_nll']:.3f}|{a['nll_median']:.3f}|{a['nll_p99']:.3f}|{a['joint_coverage90_pct']:.1f}%|{a['mean_marginal_sd_deg']:.4f}|")
        out.append('')
    out+=['## 与第 70 轮配对比较','',
          '每列为该轮减第 70 轮的差值，方括号中为按任务分层、整条示范配对重采样 20,000 次得到的 95% 百分位区间。'
          '未将同一示范内重叠的帧当作独立样本。仅作描述性比较，未校正多重比较。','',
          '|轮次|验证 NLL 差值|六轴 MAE 差值 °|±100 ms 命中率差值（百分点）|',
          '|---|---:|---:|---:|']
    for k,res in paired(d).items():
        def delta(key,n):
            v,lo,hi=res[key]
            return f'{v:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]'
        out.append(f"|{k}|{delta('nll',2)}|{delta('mae_deg',4)}|{delta('on_time_pp',1)}|")
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    scores_file=read('scores.json')
    replay(scores_file)
    b=detail(scores_file).encode('utf-8')
    dest=HERE/'details.md'
    if dest.exists():
        assert dest.read_bytes()==b
    else:
        dest.write_bytes(b)
    print('Verified 6 models and the feedback baseline for 24 demonstrations.')
