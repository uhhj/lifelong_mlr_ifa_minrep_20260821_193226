"""Public offline checks and paired descriptive uncertainty from episode summaries."""
import json
import math
from pathlib import Path
import numpy as np

from score import scores

HERE = Path(__file__).resolve().parent
EPOCHS = ['4','7','10','13','16','19','22','28','31','40','49','52','58','61','70','79','85','91','97','100']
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


def paired(d, reference='70'):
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
    for k in EPOCHS:
        if k==reference:
            continue
        diff=data(k)-data(reference)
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


def confirm(d):
    import hashlib
    index=read('inventory.json')
    done=read('completed.json')
    assert [str(e) for e in done['epochs']]==EPOCHS
    parity=read('parity.json')
    assert parity['epoch']==70 and all(parity['identical'].values())
    assert len(index['prior_predictions'])==15
    assert done['windows']==4392 and len(done['prediction_files'])==20
    assert set(index['checkpoints'])=={f'ep{int(k)-1:03d}.pt' for k in EPOCHS}
    assert index['saved_epochs']==list(range(1,101,3))
    for k,v in index['prior_predictions'].items():
        assert done['prediction_files'][k]==v
    assert index['source_sha256']==hashlib.sha256((HERE/'validate.py').read_bytes()).hexdigest()
    # Within the reports tree we also require equality to the earlier release.
    parent=HERE.parent/'piper_mlr_ifa_val24_sweep_20261216'
    if parent.is_dir():
        raw=(parent/'scores.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==index['prior_scores_sha256']
        prior=json.loads(raw)
        for f,m in prior.items():
            for k,v in m.items():
                assert v==d[f][k]
        previous=json.loads((parent/'inventory.json').read_bytes())
        for k in ['reference_sha256','index_sha256','cfg_sha256','episodes','split']:
            assert previous[k]==index[k]
        for k,v in previous['checkpoints'].items():
            assert index['checkpoints'][k]==v
    stats=read('switches.json')
    for key,runs in d['episode_scores'].items():
        assert sum(e['pred_row'] is not None and abs(e['pred_row']-e['ref_row'])<=3
                   for r in runs for e in r['events'])==stats['within_three_rows'][key]
    for k in EPOCHS:
        assert sum(k in u['unmatched'] for u in stats['unmatched_reference'])==d['metrics'][k]['all']['total']['miss']


def sensitivity(d):
    # Collapse within demonstration before comparing demonstration or task weights.
    index=read('inventory.json')
    summary={}
    for k in EPOCHS:
        rows=d['episode_scores'][k]
        a=d['metrics'][k]
        summary[k]=dict(train_nll=index['train_nll'][k],
            task_mean_nll=np.mean([a[t]['nll'] for t in TASKS]),
            task_mean_mae=np.mean([a[t]['mae'] for t in TASKS]),
            demo_mean_nll=np.mean([q['nll_sum']/q['n'] for q in rows]),
            demo_mean_mae=np.mean([sum(q['axis_abs_sum'])/(6*q['n']) for q in rows]),
            worse_nll_than_70=sum(q['nll_sum']>base['nll_sum'] for q,base in zip(rows,d['episode_scores']['70'])))
    best=min(EPOCHS,key=lambda k:d['metrics'][k]['all']['nll'])
    table=['# 验证损失与关节误差的稳健性','',
           '主表按窗口平均。任务等权先算每项任务的均值再平均，示范等权先算每条示范的均值再平均。末列用所有窗口的验证损失去掉最高 1% 后取平均。','',
           '|轮次|训练 NLL|验证 NLL|任务等权 NLL|示范等权 NLL|六轴 MAE °|任务等权 MAE °|示范等权 MAE °|去尾 NLL|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in summary.items():
        z=d['metrics'][k]['all']
        table.append(f"|{k}|{v['train_nll']:.4f}|{z['nll']:.4f}|{v['task_mean_nll']:.4f}|{v['demo_mean_nll']:.4f}|"
                     f"{z['mae']:.4f}|{v['task_mean_mae']:.4f}|{v['demo_mean_mae']:.4f}|{z['nll_trim_top1']:.4f}|")
    table+=['',f'## 与本次验证 NLL 最低的第 {best} 轮比较','',
            '每项任务独立重采样 8 条示范，三项共 24 条，配对复算 20,000 次。差值均为该轮减参照轮，括号中为 95% 百分位区间。参照轮在同一验证集上选出，区间未对选模或多重比较作校正，仅用于观察差异。','',
            '|轮次|验证 NLL 差值|六轴 MAE 差值 °|±100 ms 命中率差值（百分点）|NLL 更高的示范条数|六轴 MAE 更高的示范条数|',
            '|---|---:|---:|---:|---:|---:|']
    for k,v in paired(d,best).items():
        def band(metric,n):
            x,l,u=v[metric]
            return f'{x:+.{n}f} [{l:+.{n}f}, {u:+.{n}f}]'
        table.append(f"|{k}|{band('nll',3)}|{band('mae_deg',4)}|{band('on_time_pp',1)}|"
                     f"{v['higher_nll_demos']}/24|{v['higher_mae_demos']}/24|")
    return '\n'.join(table)+'\n'


def matched_subset(d):
    by_model={k:{(r['task'],r['time'],e['ref_row'],e['direction']):e['delta_ms']
                 for r in d['episode_scores'][k] for e in r['events']} for k in EPOCHS}
    common=set.intersection(*[{event for event,t in x.items() if t is not None}
                              for x in by_model.values()])
    assert all(len(x)==47 for x in by_model.values())
    assert len(common)==47-len(read('switches.json')['unmatched_reference'])
    assert {event[-1] for event in common}=={'open','close'}
    ordered=sorted(common)
    nclose=sum(e[-1]=='close' for e in ordered)
    result=['## 同一批配对成功的切换','',
            f'共同子集有 {len(common)} 次，其中闭爪 {nclose} 次、松爪 {len(common)-nclose} 次。以下只保留所有模型都配对成功的事件，排除时间配对分母不同带来的影响。未配对的困难事件仍计入主表的命中率分母。','',
            '|轮次|闭爪绝对误差 ms|松爪绝对误差 ms|合计绝对误差 ms|±100 ms 命中|',
            '|---|---:|---:|---:|---:|']
    for k,x in by_model.items():
        values=[abs(x[e]) for e in ordered]
        close=np.mean([abs(x[e]) for e in ordered if e[-1]=='close'])
        op=np.mean([abs(x[e]) for e in ordered if e[-1]=='open'])
        result.append(f'|{k}|{close:.1f}|{op:.1f}|{np.mean(values):.1f}|{sum(t<=100 for t in values)}/{len(ordered)}|')
    return '\n'.join(result)+'\n'


def rank_check(d):
    """Use the same paired split as the interval estimates. Split tied wins equally."""
    rng=np.random.default_rng(20261216)
    prior=d['episode_scores']['70']
    coords=np.hstack([rng.choice([i for i,r in enumerate(prior) if r['task']==task],
                                 (20000,8),replace=True) for task in TASKS])
    weights=np.array([(coords==i).sum(1) for i in range(len(prior))]).T
    assert np.all(weights.sum(1)==24)
    leave_one=1-np.eye(len(prior))
    counts=np.array([r['n'] for r in prior],dtype=float)
    def tally(w,n):
        numer=w@density
        avg=numer/(w@n)[:,None]
        wins=(avg==avg.min(1,keepdims=True))
        return (wins/wins.sum(1,keepdims=True)).sum(0)
    metrics={}
    for stat in ('nll','mae'):
        density=np.array([[r['nll_sum'] if stat=='nll' else sum(r['axis_abs_sum'])/6.
                           for r in d['episode_scores'][k]] for k in EPOCHS]).T
        assert np.allclose(density.sum(0)/counts.sum(),[d['metrics'][k]['all'][stat] for k in EPOCHS])
        metrics[stat]=(tally(weights,counts)/200.,tally(leave_one,counts))
    out=['# 哪些模型的排名稳定','',
         '每个任务各有 8 条示范。按任务分层、以整条示范为单位有放回抽样，共 20,000 次。每次让全部模型用同一批抽到的示范，按窗口汇总 NLL 和六轴 MAE。另依次排除 24 条示范中的一条，核对其余 23 条合并后排名。并列第一时平分次数。','',
         '表中比例只表示在当前验证数据上重复抽样时的排名稳定程度，不能换算为实际任务成功率或下游迁移的胜率。','',
         '|轮次|重采样 NLL 最低占比|逐条排除后 NLL 最低次数|重采样 MAE 最低占比|逐条排除后 MAE 最低次数|',
         '|---|---:|---:|---:|---:|']
    for i,k in enumerate(EPOCHS):
        out.append(f"|{k}|{metrics['nll'][0][i]:.2f}%|{metrics['nll'][1][i]:g}/24|"
                   f"{metrics['mae'][0][i]:.2f}%|{metrics['mae'][1][i]:g}/24|")
    return '\n'.join(out)+'\n'


def candidates(d):
    out=['# 早期候选与第 10 轮的配对比较','',
         '每项差值为所在行的模型减去第 10 轮。括号中为按任务分层、整条示范配对重采样 20,000 次的 95% 百分位区间。未配对预测按每条示范平均。区间仅作描述，未对选模及多重比较进行校正。','',
         '|轮次|验证 NLL 差值|六轴 MAE 差值 °|±100 ms 命中率差值（百分点）|未配对预测差值（次/条）|',
         '|---|---:|---:|---:|---:|']
    for k,values in paired(d,'10').items():
        def band(name,n):
            x,l,u=values[name]
            return f'{x:+.{n}f} [{l:+.{n}f}, {u:+.{n}f}]'
        out.append(f"|{k}|{band('nll',3)}|{band('mae_deg',4)}|{band('on_time_pp',1)}|{band('unmatched_predictions_per_episode',2)}|")
    return '\n'.join(out)+'\n'


def verify_or_write(name, text):
    output=HERE/name
    data=text.encode('utf-8')
    if output.exists():
        assert output.read_bytes()==data
    else:
        output.write_bytes(data)


if __name__=='__main__':
    scores_file=read('scores.json')
    replay(scores_file)
    confirm(scores_file)
    verify_or_write('details.md', detail(scores_file))
    verify_or_write('sensitivity.md', sensitivity(scores_file))
    verify_or_write('common_events.md', matched_subset(scores_file))
    verify_or_write('ranking.md', rank_check(scores_file))
    verify_or_write('candidates.md', candidates(scores_file))
    print('Checked 20 checkpoints and 24 demonstrations, including the prior 15 checkpoints.')
