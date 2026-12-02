"""Paired B1 summaries. Distances are in the plane of the table, in millimetres."""
from statistics import median
import json
from pathlib import Path


def natural(rows):
    if not rows:return dict(n=0)
    a=[r['current'] for r in rows];b=[r['relative'] for r in rows]
    return dict(n=len(rows),episodes=len({r['episode'] for r in rows}),
        expert_advance=median(r['expert'][1] for r in rows),
        advance=[median(v[1] for v in s) for s in (a,b)],
        paired_gain=median(y[1]-x[1] for x,y in zip(a,b)),
        reverse=[sum(v[0]<0 for v in s) for s in (a,b)],
        farther=[sum(v[1]<0 for v in s) for s in (a,b)])


def summarize(doc):
    w=doc['windows']; sw=doc['swaps']
    out={}
    for group in ['regression','archive','all']:
        rows=[r for r in w if r['group']==group or group=='all']
        fix=[r for r in rows if r['phase']=='correct']
        dz=[r for r in rows if r['phase']=='descend']
        out[group]=dict(all=natural(fix),directions={d:natural([r for r in fix if r['direction']==d])
            for d in ['left','right','far','near']},descent=dict(n=len(dz),
            level_or_up=[sum(r[key][2]>=0 for r in dz) for key in ('current','relative')],
            z_mm=[median(r[key][2] for r in dz) for key in ('current','relative')]))
    out['swaps']={}
    for view in ('overhead','both'):
        subset=[r for r in sw if r['view']==view]
        pairs={tuple(r['pair']) for r in subset}
        assert len(subset)==32 and len(pairs)==16
        def swap_measure(k):
            vals=[sum(r[k] for r in subset if tuple(r['pair'])==p)/2 for p in pairs]
            return dict(median=median(vals),correct_over_1=sum(v>1 for v in vals),
                        wrong_over_1=sum(v< -1 for v in vals))
        out['swaps'][view]={k:swap_measure(k) for k in ('current','relative')}
    assert out['regression']['all']['n']==101 and out['archive']['all']['n']==82
    assert out['all']['descent']['n']==29
    return out


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    doc=json.loads((root/'outcomes.json').read_bytes())
    assert summarize(doc)==json.loads((root/'scores.json').read_bytes())
    fit=json.loads((root/'fit.json').read_bytes())
    assert fit['head_sha256']==doc['identity']['head_sha256']
    assert fit['parent_sha256']==doc['identity']['parent_sha256']
    assert len(fit['loss'])==fit['epochs']==50 and fit['train_episodes']==len(set(fit['train_ids']))==74
    assert set(fit['train_ids']).isdisjoint(doc['replay_ids'])
    assert len(set(doc['replay_ids']))==52
    print('PASS 74 train, 52 held-out, 212 natural windows and 64 directed swaps')
