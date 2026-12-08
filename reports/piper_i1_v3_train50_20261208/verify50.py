"""Recompute episode totals and rates from lightweight metadata."""
from pathlib import Path
import json
d=json.loads(Path(__file__).with_name('evidence.json').read_bytes())
s=d['selection'];splits=s['splits'];a=d['audit'];rows=d['coverage']
ids={k:set(x['ids']) for k,x in splits.items()}
assert [len(ids[k]) for k in ('train','val','test')]==[50,8,8]
assert len(set.union(*ids.values()))==66
drop={x['id'] for x in s['excluded']}
assert len(drop)==11 and not drop & set.union(*ids.values())
assert {x['id'] for x in rows}==ids['train']|drop
for x in s['excluded']:
    assert x['retained_id'] in ids['train'] and x['distance_px']<=1 and x['max_axis_deg']<=5
for x in rows:
    assert x['selected']==(x['id'] in ids['train'])
    assert sum(hi-lo+1 for lo,hi in x['ranges_in_trimmed_episode'])==x['matched']==x['left']+x['right']
    assert x['selected'] or not any(x[k] for k in ['matched','rare','extreme'])
for key,data,counts in [('before',rows,s['before']),('after',[x for x in rows if x['selected']],splits['train']['counts'])]:
    assert len(data)==a[key]['episodes']==counts['episodes']
    assert sum(x['ordinary'] for x in data)==counts['ordinary']
    assert sum(x['first'] for x in data)==counts['startup']
    assert sum(x['matched'] for x in data)==counts['correction_windows']==231
    assert sum(x['matched']>0 for x in data)==counts['correction_episodes']==29
    assert sum(x['rare'] for x in data)==9 and sum(x['rare']>0 for x in data)==4
    assert round(100*a[key]['matched_slots']/a[key]['sample_slots'],4)==a[key]['percent']
    print(key,a[key]['episodes'],counts['single'],a[key]['percent'])
for k in ('val','test'):assert d['hashes'][k+'.npy']==s['source'][k+'.npy']
assert a['holdout_identical'] and a['cpu_pack']==5
assert a['before']['sample_slots']==a['after']['sample_slots']==512150
print('relative gain %',round(100*(a['after']['matched_slots']/a['before']['matched_slots']-1),3))
