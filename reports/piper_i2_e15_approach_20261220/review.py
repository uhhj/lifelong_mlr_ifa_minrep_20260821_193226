"""Recompute key comparisons from the reviewed aggregates only. No model or device."""
from pathlib import Path
from hashlib import sha256
import json,math
folder=Path(__file__).parent
def data(name):return json.loads((folder/(name+'.json')).read_bytes())
p,s,t,c,g,a,w,d=map(data,['provenance','selection1','selection2','test','integrity','arms','replay','dispatch'])
for name,digest in p['code'].items():
    assert sha256((folder/name).read_bytes()).hexdigest()==digest
split=p['split']
assert [split['partitions'][k]['windows']for k in ('train','val','test')]==[21150,3408,3321]
assert [split['partitions'][k]['episodes']for k in ('train','val','test')]==[50,8,8]
assert [split['e15_training_demos'],split['e15_windows']]==[10,4567]
assert len(p['initial_smoke'])==len(p['second']['smoke'])==8
src=p['validation_sources']
assert len(src)==len(set(z['source']for z in src))==25
assert not {z['source']for z in src}.intersection(z['hash']for z in p['archive']['inputs'])
assert [sum(x['held']==h and x['off_path']==o for x in src)for h in [False,True]for o in [False,True]]==[15,3,5,2]
assert not [v for v in src if not v['off_path']and v['pull_mm']<=44]
assert split['a23_epoch']==c['check']['entry_epoch']==13
assert split['a23']==g['jaw']==c['check']['jaw_step']
assert split['e15']==g['frozen'] and split['gripper']==[5,30,55]
assert split['transport']=='pika_usb17' and split['duration']==30
assert len(c['check']['changed'])==12 and all(x.startswith('policy_head.')for x in c['check']['changed'])
assert p['station_unchanged'] and g['station_unchanged'] and d['unchanged']
assert g['sha']==p['final_weight'][1] and g['head']==t['sha']
assert p['hashes']['selection']==p['archive']['selection']
assert p['hashes']['selection2']==c['results']['selection_sha']
def objective(a,b):
    return (a['total_deg']+a['approach_deg']+a['late_deg']+.6*a['j46_deg']+
        .1*a['app_mm']+a['app_lift']+1-a['late_lift']+
        .18*b['on_mm']+.12*b['contact_mm']+.35*b['j46err']+1.8*(1-b['turn_all'])+
        .6*(1-b['turn_down'])+1-b['shift_x']+1-b['contact_down']+b['contact_lift']+
        .7*b['j6pos']+b['turn_lift']+.65*b['late_distill_deg']+.045*b['late_drift_mm']+
        .3*(1-a['overshoot_x']))
for r in (s,t):
    assert len(r['all'])==4 and {q['updates']for q in r['all']}=={2400}
    best=min(r['all'],key=lambda z:z['best']['val']['score'])
    assert best['variant']==r['selected'] and best['sha']==r['sha'] and best['best']['step']==r['step']
    for z in r['all']:
        assert z['base']==g['frozen'] and z['jaw']==g['jaw'] and z['frozen_ok']
        assert z['variant']in a
        if r is t:
            v=z['best']['val']
            assert math.isclose(v['score'],objective(v['original'],v['held']))
            assert sum(z['samples'])==z['batch']
assert s['selected']=='strong' and t['selected']==g['selected']=='steady' and t['step']==g['step']==1440
assert [v['n']for v in g['observations']]==[148,142,704]
assert sum(x['head_disagreements']for x in g['observations'])==0
assert all(x['arm_parity']for x in g['observations'])
assert all(x['disagree']==[0]*5 for x in p['archive']['inputs'][:2])
assert all(x['goal_delay_ms']==[0]for x in g['observations'][:2])
assert [e[2]for e in g['observations'][2]['goals']]==[55,5,55,30,55,5]
for name,expect in [('e15',[51,0,0,23,0,118,471]),('steady',[6,65,23,0,23,125,468])]:
    b=w[name]
    def total(k,m):return sum(v[k][m]for v in b[:2])
    y=[total('early','j6pos'),total('drift','xneg'),total('critical','down'),
        total('critical','lift5'),total('critical','xyz_return'),b[2]['handle']['concordant'],b[2]['later']['concordant']]
    assert y==expect
    assert y[:5]==[sum(v[k]for v in a[name][:2])for k in ['positive6','xneg','down','lift5','all']]
    assert total('early','n')==56 and total('drift','n')==65 and total('critical','n')==23
    assert b[2]['handle']['moving']==125 and b[2]['later']['moving']==556
    assert b[2]['pull']['n']==69 and b[2]['pull']['forward']==0
    print(name,y)
for version,angle,xz in [('old',5,0),('new',65,57)]:
    assert sum(q[version]['drift']['angle_closer']for q in g['observations'][:2])==angle
    assert sum(q[version]['drift']['xz_closer']for q in g['observations'][:2])==xz
    m=g['observations'][2][version]
    assert m['return']['lift']==[26,27] and m['approach']['correct']==w['e15' if version=='old' else 'steady'][2]['handle']['concordant']
    assert sum(m[stage]['correct'] for stage in m if stage!='approach')==w['e15' if version=='old' else 'steady'][2]['later']['concordant']
assert g['observations'][2]['goal_delay_ms']==[59.5,67,191.1,263.5,140.2]
assert [next(x[1]for x in q['stage']if x[2]==6)for q in p['archive']['inputs']]==[3.36,3.231,16.2238]
assert sum(q['new']['critical']['xz_closer']for q in g['observations'][:2])==23
assert [z['old']['parity']for z in d['cases']]==[0,0]
for k,n in [('down',21),('xyz',14)]:
    assert sum(z['new']['turn']['from_measured'][k]for z in d['cases'])==n
assert sum(z['new']['drift']['from_measured']['xyz']for z in d['cases'])==65
assert sum(z['new']['turn']['command_step']['down']for z in d['cases'])==23
old,new=[c['results'][k]for k in ['baseline','steady']]
for k,ref in [('old',old),('new',new)]:
    e=c['check'][k]['episodes']
    assert len(e)==8 and sum(x['n']for x in e)==3321
    for label,count,metric in [('all_deg','n','total_deg'),('j46_deg','n_app','j46_deg'),('approach_mm','n_app','app_mm')]:
        avg=sum(x[label]*x[count]for x in e)/sum(x[count]for x in e)
        assert abs(avg-ref[metric])<.00001
    print(k,'test',ref['total_deg'],ref['j46_deg'])
assert sum(x['all_deg']<y['all_deg'] for x,y in zip(c['check']['new']['episodes'],c['check']['old']['episodes']))==6
assert new['opposite_x']<old['opposite_x'] and new['overshoot_x']>old['overshoot_x']
assert c['nll']['test']['selected']['I2']['six']['mean']>c['nll']['test']['original']['I2']['six']['mean']
print('PASS 8 runs, 19200 updates, 994 replay steps, unchanged A23, validation-only selection')
