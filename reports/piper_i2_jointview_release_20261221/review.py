"""Public aggregate consistency checks. Requires only Python and the adjacent inputs."""
from pathlib import Path
import json,math,ast
D=Path(__file__).resolve().parent
def read(n):return json.loads((D/(n+'.json')).read_bytes())
assert __debug__
for p in D.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
v=read('evidence');t=read('field');d=read('demo');z=read('diagnosis');a=read('conditions')
assert v['station_unmodified'] and v['latest_count']==3 and v['files']==205
assert v['registry']=='9f5fd567970388a163dfc17e3a771dc6fa0dbfd47031f9a1d0659424a14861c6'
assert v['runner']=='d94bbe1b71fef8ffd56ac2a9c53264924e0c15a16f5d7ed99a2f4be4f1fb7980'
obs=t['observations']
assert [b['n']for b in obs]==[43,880,899,704]
assert sum(o['n']for o in obs)==v['local_check']['windows']
for b,src in zip(obs,v['inputs']):
    assert (b['source'],b['inputs'],b['motor_hash'])==(src['digest'],src['inputs'],src['motor'])
    assert b['stop_ack']
    assert [(i,mm)for i,_,mm in b['commanded']]==[(i,mm) for j,(i,_,mm)in enumerate(b['writes']) if j==0 or mm!=b['writes'][j-1][2]]
    if 'arrivals'in b:
        h=b['arrivals']
        assert h['85']['seconds']<=h['90']['seconds']<=h['95']['seconds']
        for x in h.values():
            end=b['elapsed'] if b['id']==3 else b['writes'][2][1]
            assert abs(x['seconds']+x['remaining']-end)<.0002
assert obs[0]['feedback']['out_of_range']>100 and [k[2]for k in obs[0]['writes']]==[55]
assert [b['pick4']for b in obs[:3]]==[0,319,0]
assert obs[1]['writes'][2][1]<obs[1]['handoff']<obs[1]['writes'][3][1]
assert obs[1]['writes'][2][2]==obs[1]['writes'][3][2]==55 and v['m5_event'][3]==[600,'refresh']
assert [r[2] for r in obs[2]['writes']]==[55,5,55,5]
assert abs(obs[2]['fixed']['duration']-15.3756)<.0001
for u in v['can']['summary'][2]['joint'].values():assert u['n']==3075 and u['unique']==1
assert v['can']['summary'][2]['can_errors']==0
for i,n in [(1,260),(2,559)]:
    b=obs[i]['plateau']
    assert b['n']==b['hold_choices']==n and b['gap_margin_max']<0 and b['latency_ms'][2]<40
    assert b['min_sustain']>.999 and b['cue_max']<1e-8
for f in t['loaded']:
    assert abs(f['release']-f['close']-f['held'])<.00002
    for e in ['plus_one','above_15','above_20','above_50']:
        assert abs(f[e]['s']-f[e]['lag']-f['release'])<.00002
    interval=f['above_50']['lag']-f['plus_one']['lag']
    assert .40<interval<.46
assert abs(obs[1]['arrivals']['90']['remaining']+t['loaded'][0]['above_50']['lag']-obs[1]['elapsed_to_open'])<.0002
for k,n,stat in [('train',50,7),('val',8,2)]:
    r=d['response'][k]
    assert r['episodes']==r['valid_release']==r['release']['original']==n and r['release']['static_10']==stat
    assert r['annotated']['original']==0 and r['previous']['original']==0
    assert r['offset'][0]>0
assert d['timing']['count']==50 and d['timing']['valid']==49 and d['timing']['increasing']==0
for k,(x,y)in enumerate(zip(z['runs'],a['runs'])):
    assert x['rows']==y['rows']==[561,899][k] and x['actions_equal'] and y['actions_equal']
    assert x['matching_class'] and x['disagreements']==x['batch_classes']==0
    assert x['max_batch_error']==x['max_logit']==x['max_rad']==0 and y['max_logit']==y['max_rad']==0
    h=x['sensitivity']
    for name in ('identity','before_retain','zero_held_features'):
        assert h[name]['late']==h['matched']['late']
    assert len(y['indices'])==12
    for key,value in y['variants'].items():
        assert value['n']==12*49 and value['open']==sum(value['at_each'])
    assert y['variants']['width']['open']==[72,6][k]
    assert y['variants']['pose']['open']==[55,97][k]
    assert y['variants']['matched']['open']==y['variants']['without_settle_cues']['open']==0
print('PASS 3 field runs + M7, 2526 dispatch windows, 1460 reproduced, 50/8 jaw audit, 6 loaded releases')
