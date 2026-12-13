"""Read-only B3 staged audit. Supply policy_runs, console, training cache and J phase marks."""
from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone, timedelta
import sys
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def quant(x):
    return np.round(np.percentile(x,[0,10,25,50,75,90,100]),2).tolist()

def report(logs,station,cache,marks):
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    files=sorted(f for f in logs.glob("20261213_*_B3-Drawer-J35-*jsonl")
                 if '221755'<=f.name[9:15]<='223158')
    assert len(files)==10
    train=[m for m in read(marks) if m['split']=='train']
    assert len(train)==50
    state=np.load(cache/'state.npy',mmap_mode='r')
    valid=np.load(cache/'gripper_valid.npy',mmap_mode='r')
    xyz=fk(state[:,:6].astype(float))[0]
    at=lambda k: np.array([m[k] for m in train])
    shift=(xyz[at('release')]-xyz[at('close')])[:,:2]
    axis=np.median(shift/np.linalg.norm(shift,axis=1,keepdims=True),axis=0)
    x,y=axis/np.linalg.norm(axis)
    basis=np.array([[x,y,0],[-y,x,0],[0,0,1]])
    demo={}
    for label,ids in [('pre10',at('close')-10),('close',at('close')),
                      ('plus12',at('close')+12),('pull10',at('pull10'))]:
        assert np.all(valid[ids]) and np.all(ids>=at('start')) and np.all(ids<at('stop'))
        demo[label]=np.round(state[ids,6].astype(float),2).tolist()
    result=[]
    for index,f in enumerate(files,1):
        ev=rows(f)
        assert sum(e['event']=='start' for e in ev)==1
        assert ev[0]['gripper_transport']['opcode']=='0x17'
        assert ev[-1]['event']=='end' and '已收到从臂 STOP 反馈' in ev[-1]['detail']
        path=f.with_suffix('')/'inputs.jsonl'
        inp={r['stamp']:r for r in rows(path) if r['mode_at_query']=='execute'}
        s=[r for r in ev if r.get('sent') and r.get('mode')=='execute']
        plans=[inp[r['stamp']]['plan'] for r in s]
        assert all(len(inp[r['stamp']]['window'])==8 and p['ready'] and not p['missing_state_indices']
                   for r,p in zip(s,plans))
        for r,p in zip(s,plans):
            target=30 if p['jaw_intent'] in ('CLOSE','HOLD') else 70
            assert r['sent'][6]==r['pika_target_mm']==target
            if r['pika_write_sent']:
                assert r['pika_17_dispatch']['sent_mm']==target
        stamp=np.array([r['stamp'] for r in s])
        t=np.round((stamp-stamp[0])*1e-9,3)
        widths=np.array([r['q'][6] for r in s])
        amps=np.array([r['gripper_at_image']['current_ma'] for r in s])
        points=fk(np.array([r['q'][:6] for r in s]))[0]@basis.T
        switches=[j for j,r in enumerate(s) if r['pika_write_sent']]
        first=next((j for j,r in enumerate(s) if r['pika_target_mm']==30),None)
        post=next((j for j,p in enumerate(plans) if p['policy_stage']=='post'),None)
        times=(ev[0]['wall_ns']-ev[0]['mono_ns']+s[0]['mono_ns'])/1e9
        wall=datetime.fromtimestamp(times,timezone(timedelta(hours=8))).strftime('%H:%M:%S')
        reason=ev[-1]['detail'].split('；')[0]
        last=list(inp.values())[-1]
        follow=list(inp.values())[-2]
        end=dict(reason=reason,stop=True,last_query_mm=round(last['q'][6],2),
                 last_sent_measured_mm=round(s[-1]['measured_at_send'][6],2),
                 last_history=len(last['window']),camera_delta={})
        for k in ('external','wrist'):
            a,b=[r['cameras'][k] for r in (follow,last)]
            end['camera_delta'][k]=[b['sequence']-a['sequence'],round((b['host_monotonic_ns']-a['host_monotonic_ns'])*1e-6,2)]
        entry=dict(run=index,clock=wall,variant='OBS35' if 'OBS35' in f.name else 'JP010',
                   steps=len(s),duration_s=t[-1],start_mm=round(widths[0],2),end=end,
                   log_sha=digest(f),inputs_sha=digest(path),checked_steps=len(plans),
                   switches=[[j+1,t[j],s[j]['pika_target_mm'],round(widths[j],2),plans[j]['policy_stage']] for j in switches])
        if first is not None:
            assert first in switches and post is not None and post>first
            assert all(p['policy_stage']=='J35' for p in plans[:post])
            assert all(p['policy_stage']=='post' for p in plans[post:])
            assert plans[post]['recomputed'] and plans[post]['offset']==0
            j=first
            assert t[j+12]-t[j]<.42
            under=next((k for k in range(j,len(s)) if widths[k]<60),None)
            dt=lambda k:round(float(t[k]-t[j]),3) if k is not None else None
            def sample(k):
                return [k+1,dt(k),round(widths[k],2),int(amps[k]),s[k]['pika_target_mm']]
            sample_ids=sorted(set([j-10,j-5,j,j+6,j+12,post,len(s)-1]))
            entry.update(first=j+1,post=post+1,close_s=t[j],under60_s=dt(under),
                         sample=[sample(k) for k in sample_ids],pre10=round(widths[j-10],2),
                         plus12=round(widths[j+12],2),current12=int(amps[j+12]),
                         med_current=round(float(np.median(amps[j+6:j+13])),2),
                         height_offset_mm=round(float(points[j,2]-np.median(xyz[at('close'),2])),2),
                         toward_offset_mm=round(float(points[j,0]-np.median(xyz[at('close')]@basis[0])),2))
            end['tail']=[sample(k) for k in range(len(s)-6,len(s))]
            if index in [3,7]:
                indices=[74,92,242,243,298,319,341,345,396,400,401,415,423,439] if index==3 else [111,129,191,219,220,281]
                entry['path_since_close']=[sample(k-1)+[np.round(points[k-1]-points[j],2).tolist(),
                                plans[k-1]['jaw_intent']] for k in indices]
        else:
            assert post is None
        result.append(entry)
    return dict(runs=result,training=demo,quantiles={k:quant(v) for k,v in demo.items()},
                fingerprints={p.name:digest(p) for p in [station/'i1_eef_ik.py',marks,cache/'state.npy',
                              cache/'gripper_valid.npy',station/'b3_state5_policy.py',station/'runner.py']},
                axis=basis[0].tolist())

if __name__=='__main__' and len(sys.argv)==5:
    print(json.dumps(report(*map(Path,sys.argv[1:5])),ensure_ascii=False,indent=2))
