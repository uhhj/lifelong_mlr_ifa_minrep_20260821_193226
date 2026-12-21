"""Recheck published metadata using only the standard library, with no device access."""
from pathlib import Path
import hashlib,json,struct,ast
D=Path(__file__).resolve().parent
def read(k):return json.loads((D/(k+'.json')).read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
v=read('deployment')
r=read('replay')
c=read('checks')
assert __debug__
for fn,h in v['scripts'].items():
    assert Path(fn).name==fn and fn.endswith('.py')
    assert sha((D/fn).read_bytes())==h
    ast.parse((D/fn).read_text(encoding='utf8'))
a=v['installed'];delta=a['changed'];pid=r['profile']
assert a['old_count']==47 and a['count']==48 and a['unchanged']==v['preserved']==201
assert set(v['delta'])=={'version','pick4','arm_adapter'}
assert v['manual_same'] and v['pid_match'] and v['menu_same'] and v['menu']['id']==pid
assert r['step']==1560 and r['approach']['step']==1440 and r['pick4']['step']==900
assert r['manifest']==v['stage']['bundle']=='b64f731f013d62d50d04562bee7af395aae73e4850b012ac2de22ecff7df898e'
assert r['pick4']['weights']=='f93d651d41c7d1560824d9291bc55c6342380d892c2ffe1891073b80e786de27'
assert r['residual']['epoch']==r['jaw_epoch']==15 and r['parent_jaw_epoch']==13
assert r['registry']==delta['profiles.json'] and r['runner']==delta['runner.py']
assert v['stage']['before']==a['old_registry'] and r['adapter']==delta['jointview_predictor.py']==v['scripts']['jointview_predictor.py']
assert r['duration']==v['duration']==30 and v['usb']=='pika_usb17'
assert r['execution']=='mock' and r['hardware_commands']==0 and r['native_can_offline_verified']
assert r['pipeline']==dict(cameras=2,frames=8,short_histories=7,message_goal=55)
assert r['dispatch_mm']==[55,5,55,30,55] and len(r['decoded_mm'])==5
assert max(abs(a-b)for a,b in zip(r['dispatch_mm'],r['decoded_mm']))<.017
assert all(x['hardware_commands']==0 for x in c.values())
rows=r['windows']
m=c['dispatch']
assert len(rows)==len(m['rows'])==6 and r['reset_checks']==12
assert [u['n']for u in rows]==[598,843,658,395,876,704] and sum(u['n'] for u in rows)==r['n']==4074
assert sum(u['parent_exact']for u in rows[:5])==1775 and sum(u['stage4']for u in rows)==1860
for i,(q,s)in enumerate(zip(rows,m['rows']),1):
    assert q['trial']==s['trial']==i and q['n']==s['windows']==q['stage4']+q['parent_exact']
    assert q['max_error_rad']<1e-6 and s['max_error_rad']<.00002 and q['goal_differences']==0
    assert q['changes']==[list(x)for x in zip([0]+s['indices'],s['goals'])]
    assert len(s['usb_events'])==s['simulated_usb_writes']
    assert [p for j,p in enumerate(s['usb_events'])if not j or p[1]!=s['usb_events'][j-1][1]]==q['changes']
    changes=dict(q['changes']);goals=[]
    for j in range(q['n']):
        if j in changes:goal=changes[j]
        goals.append(goal)
    assert [goals.count(x)for x in (5,30,55)]==q['counts'] and sum(q['counts'])==q['n']
    assert sha(struct.pack('<%dq'%len(goals),*goals))==q['targets']==s['target_hash']
    assert (30 in goals)==(i==6)
assert rows[-1]['changes'][3:5]==[[365,30],[478,55]]
prod=c['production']
assert prod['proof']==delta['verified-'+pid+'.json']
assert prod['threads']==4 and prod['jit']=='default' and prod['pipeline']==r['pipeline']
for key in ('profile','decoded_mm','dispatch_mm'):assert prod[key]==r[key]
for k in ('axes','targets','changes','images','phases','stage4','parent_exact'):
    assert prod['windows'][0][k]==rows[-1][k]
tests=c['diagnostic']['tests']
assert [int(t['accepted']) for t in tests]==[0,1,1,1,0,0,0,0]
for t in tests:
    if not t['accepted']:
        ev=t['events']
        assert ev[:2]==['stop','off'] and ev.index('history')>1 and ev[-1]=='end'
live=v['preview_status'];p=live['measurements'];n=p['verified_eight']
assert live['mode']=='preview' and live['profile']==pid and live['selected'] and live['manual_preserved']
assert not live['execution_started'] and live['hardware_commands']==live['can_tx_delta']==0
assert live['can_error_deltas']==[0,0] and live['can_rx_delta']>0 and live['usb_online'] and p['opcode']=='0x17'
assert n==live['full_predictions']==p['device_counter_windows']['both_consecutive']==2961
assert p['arm']=={'steady':n} and p['goals']=={'55':n} and live['button']=='disabled'
assert p['after_first_over_150ms']==0 and p['after_first_ms'][2]<150 and p['first_ms']>600
for block in (v['passive_status'],v['second_passive']):
    assert block['tx_delta']==0 and list(block['status'])==['0001010001000000']
    assert len(block['motors'])==6 and len(block['pairs'])==3 and min(block['pairs'].values())>=299
print('PASS 48 profiles, 4074 replayed, 704 rechecked, 2961 valid live windows, no actuation, execution NOT ready')
