"""Verify the paired comparisons and reproduce the published counts."""
import json
from pathlib import Path
base=Path(__file__).parent
def load(k):return json.loads((base/k).read_bytes())
for e in ['7','15']:
    original=load('../piper_i2_width_delta_20261217/E'+e+'.json')
    methods={m:load('E'+e+'_'+m+'.json') for m in ['absolute','delta','hybrid','measured']}
    for m,rows in methods.items():
        assert len(rows)==8 and sum(r['pre'] for r in rows)==990
        assert sum(r['contact']for r in rows[:2])==0
        if m in ('absolute','delta'):
            for r,o in zip(rows,original):
                assert r['early']==o[m]['approach_close'] and r['switch']==o[m]['approach_switch']
                for tag in ['handle','cube']if 'handle'in r else []:
                    x=r[tag];y=o[m][tag]
                    assert x['early']==y['hold']['opens']
                    assert x['fixed']['before']==y['fixed_before_rise']
                    for src,dst in [('fixed','frozen'),('actual','actual')]:
                        assert x[src]['longest']==y[dst]['longest']
                        assert x[src]['open']==y[dst]['opens']
        if m in ('hybrid','measured'):
            assert [r['first_close']for r in rows]==[r['first_close']for r in methods['absolute']]
        totals=[sum(r[k]for r in rows)for k in ['early','switch']]
        for tag,size in [('handle',334),('cube',480)]:
            parts=[r[tag]for r in rows[3:]]
            assert sum(t['hold']for t in parts)==size
            assert not any(t['core']for t in parts)
            totals.extend([sum(t['early'] for t in parts),sum(t['fixed']['before']>0 for t in parts),
                sum(t['fixed']['consecutive_before']>=2 for t in parts)])
            if tag=='cube':assert all(not any(t['sensitivity']) and not t['early'] for t in parts)
            if m=='hybrid' and tag=='handle':
                assert all(t['fixed']['longest']==1 for t in parts)
        print(e,m,*totals)
