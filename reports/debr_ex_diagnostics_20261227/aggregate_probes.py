"""Aggregate scalar only results from probe.py, with equal weights for suite-seed-task units."""
from recompute import readl,table,here
from statistics import mean
import math
def summarize():
    data=readl(here/'probe.jsonl')
    cases=readl(here/'cases.jsonl')[:-1]
    digests={(f"{a['suite']}_{a['seed']}",a['group']):a for a in cases}
    assert len(data)==162 and len(digests)==33
    for row in data:
        assert all(math.isfinite(v)for v in row.values() if isinstance(v,float))
        if row['kind']=='route':
            assert row['sha']==digests[row['case'],row['sel']+('_EX'if row['ex']else '')]['checkpoint']
            assert row['n']==192 and row['outside']>0 and 0<=row['hit']<=1
        if row['kind']=='label':
            assert row['sha']==digests[row['case'],'Random']['pretrain'] and row['n']==192
    metrics={'label':['original','aligned','fraction_larger'],
             'route':['selected_cost','hit','regret','outside_cost','outside_hit'],
             'density':['dense5','sparse5','dense10','sparse10','dense20','sparse20','mean_dist','radius']}
    for kind,columns in metrics.items():
        results=[]
        for suite in ('OBJECT','GOAL'):
            runs=[r for r in data if r['kind']==kind and r['case'].startswith(suite)]
            for group in sorted(set((r.get('sel','base'),r.get('ex',''))for r in runs)):
                sel,ex=group
                rows=[r for r in runs if (r.get('sel','base'),r.get('ex',''))==group]
                assert sorted((r['case'],r['task'])for r in rows)==[(f'{suite}_{seed}',t)for seed in (41,42,43)for t in (6,7,8)]
                rec=dict(suite=suite,selector=sel,EX=ex,windows=sum(r['n']for r in rows))
                if kind=='route':rec['outside_n']=sum(r['outside'] for r in rows)
                if kind=='density':rec['valid_selected']=sum(r['used']for r in rows)
                if kind=='label':rec['units_larger']=sum(r['aligned']>r['original']for r in rows)
                for c in columns:rec[c]=mean(r[c]for r in rows)
                results.append(rec)
                print(kind,*[round(v,6)if type(v)==float else v for v in rec.values()])
        table(kind+'.csv',results)
if __name__=='__main__':summarize()

