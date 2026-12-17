"""Recheck model, partition and event summaries without private data."""
import json,hashlib
from pathlib import Path
base=Path(__file__).parent
def get(k):return json.loads((base/k).read_bytes())
a=get('verification.json')
for k,h in a['sources'].items():
    assert hashlib.sha256((base/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h
assert a['checked']['smoke'] and a['checked']['base']==a['parent']
assert a['checked']['splits']['train']['usable']==20711
assert a['checked']['splits']['val']['usable']==3316
assert a['holdout']['valid']==3317 and a['holdout']['episodes']==8
p=a['training']['protocol']
assert p['epochs']*p['steps']*p['batch']==p['draws']==622080
assert p['near_draws']==250991
for m,report in a['training']['models'].items():
    assert report['selected']==min(report['curve'],key=lambda ep:ep['score'])
    assert report['selected']['epoch']==13 and report['sha256']==a['files'][m+'.pt']
rows=a['field']['rows']
assert len(rows)==8 and a['station_unchanged']
assert all(x['base_mm_error']==0 for x in rows)
assert all(x['arm_tip_error_mm']==0 for x in rows[:4])
assert all(x['blind_error']==0 for x in rows[3:])
for m in ('base','full','no_width'):
    v=get(m+'.json')
    assert [t['n'] for t in v]==[x['n']for x in rows]
    assert sum(x['pre']for x in v)==990
    print(m,'approach',sum(x['early']for x in v),'switches',sum(x['switch']for x in v),'failed contact',sum(x['contact']for x in v[:2]))
    for tag,n in [('handle',334),('cube',480)]:
        s=[x[tag] for x in v[3:]]
        assert sum(t['hold_n']for t in s)==n
        for t in s:
            if m=='no_width':assert t['fixed']==t['actual']
            assert t['early']==sum(end-start+1 for start,end in t['hold_spans'])
            assert t['before']==sum(max(0,min(t['rise'],end+1)-start)for start,end in t['fixed'])
            assert t['before_new']==t['before_new_sensitivity'][2]
            assert t['no_early_and_new']==(not t['early'] and bool(t['before_new']))
        print(tag,'early',sum(t['early'] for t in s),'early episodes',sum(t['early']>0 for t in s),
              'on-time edges',sum(t['before_new']>0 for t in s),'clean+edge',sum(t['no_early_and_new'] for t in s),
              'uninterrupted',sum(t['no_early_and_new'] and t['open_to_end'] for t in s))
