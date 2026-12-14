"""Read-only B3 OBS35 70/55 matched-policy comparison. Supply policy_runs, console, training cache and J phase marks."""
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
    key='B3-Drawer-J35-OBS35-20261213'
    files=sorted(p for p in logs.glob('*_'+key+'.jsonl') if
        '20261213_221755'<=p.name[:15]<='20261213_222457' or
        '20261213_230114'<=p.name[:15]<='20261214_131912')
    assert len(files)==11
    base=rows(files[0])[0]['policy']
    def same(x):return {k:v for k,v in x.items() if k!='gripper_open_mm'}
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
        opening=70 if index<=5 else 55
        assert same(ev[0]['policy'])==same(base)
        gc=ev[0]['gripper_control']
        assert gc['open_mm']==ev[0]['policy']['gripper_open_mm']==opening
        assert gc['close_mm']==30 and gc['midpoint_mm']==50
        path=f.with_suffix('')/'inputs.jsonl'
        inp={r['stamp']:r for r in rows(path) if r['mode_at_query']=='execute'}
        s=[r for r in ev if r.get('sent') and r.get('mode')=='execute']
        plans=[inp[r['stamp']]['plan'] for r in s]
        assert all(len(inp[r['stamp']]['window'])==8 and p['ready'] and not p['missing_state_indices']
                   for r,p in zip(s,plans))
        for r,p in zip(s,plans):
            target=30 if p['jaw_intent'] in ('CLOSE','HOLD') else opening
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
        wall=datetime.fromtimestamp(times,timezone(timedelta(hours=8))).strftime('%m-%d %H:%M:%S')
        reason=ev[-1]['detail'].split('；')[0]
        last=list(inp.values())[-1]
        follow=list(inp.values())[-2]
        end=dict(reason=reason,stop=True,last_query_mm=round(last['q'][6],2),
                 last_sent_measured_mm=round(s[-1]['measured_at_send'][6],2),
                 last_history=len(last['window']),camera_delta={})
        for k in ('external','wrist'):
            a,b=[r['cameras'][k] for r in (follow,last)]
            end['camera_delta'][k]=[b['sequence']-a['sequence'],round((b['host_monotonic_ns']-a['host_monotonic_ns'])*1e-6,2)]
            if end['last_history']==1:
                timing=path.parent/f'camera_timing_{k}.jsonl'
                data=[u for u in rows(timing) if u.get('kind')=='frame'
                      and a['host_monotonic_ns']<=u['host_monotonic_ns']<=b['host_monotonic_ns']]
                assert data[0]['sequence']==a['sequence'] and data[-1]['sequence']==b['sequence']
                end[k]=dict(sha=digest(timing),rows=len(data),
                    counters=[[u.get(n) for n in ('sequence','device_frame_counter','v4l2_sequence')] for u in data],
                    device_us=[u.get('device_pts_us') for u in data])
        no=index if index<=5 else index-5
        entry=dict(no=no,clock=wall,opening=opening,steps=len(s),duration=t[-1],end=end,
                   start_mm=round(widths[0],2),last_mm=round(widths[-1],2),
                   log_sha=digest(f),inputs_sha=digest(path),first_stage=plans[0]['jaw_intent'],
                   post=post+1 if post is not None else None,
                   writes=[[j+1,t[j],s[j]['pika_target_mm'],round(widths[j],2)] for j in switches])
        if first is not None:
            entry.update(first=first+1,at_s=t[first],width=round(widths[first],2),handoff_current=int(amps[post]))
            assert post>first and all(p['policy_stage']=='post' for p in plans[post:])
        # Approach then close, not a CLOSE/HOLD already present at startup.
        c=next((k for k in switches if k>0 and s[k-1]['pika_target_mm']==opening and s[k]['pika_target_mm']==30),None)
        entry['approach_close']=c is not None
        if c is not None:
            assert c==first and c>=10 and len(s)>c+12
            r=c+12
            assert .38<=t[r]-t[c]<=.42
            def snap(j):
                return dict(step=j+1,time=t[j],width=round(widths[j],2),current=int(amps[j]),target=s[j]['pika_target_mm'],
                            intent=plans[j]['jaw_intent'],position=np.round(points[j]-points[c],2).tolist())
            entry.update(before=snap(c-10),close=snap(c),at400=snap(r),last=snap(len(s)-1),
                        min_mm=round(float(min(widths[c:])),2),
                        again=sum(s[k]['pika_target_mm']==opening for k in switches if k>c))
            h=next((k for k in range(c,len(s)) if widths[k]<=32),None)
            if h is not None:
                release=next((k for k in switches if k>h and s[k]['pika_target_mm']==opening),len(s))
                z=release-1
                loc=points[h:release]-points[h]
                preds=fk(np.array([r['ode_raw_target'][:6] for r in s]))[0]@basis.T
                targets=fk(np.array([r['sent'][:6] for r in s]))[0]@basis.T
                blocks=[]
                for k in range(h,release-7):
                    if (plans[k]['offset']!=0 or plans[k+7]['offset']!=7 or
                        plans[k]['chunk_stamp']!=plans[k+7]['chunk_stamp']):continue
                    assert all(s[j]['pika_target_mm']==30 for j in range(k,k+8))
                    blocks.append([k+1,round(float(preds[k+7,0]-points[k,0]),2),
                                   round(float(targets[k+7,0]-points[k,0]),2),
                                   round(float(points[k+7,0]-points[k,0]),2)])
                steps=list(range(h,release,15))+[z]
                entry['narrow']=dict(reached=snap(h),delay=round(float(t[h]-t[c]),3),end_step=z+1,
                    observed=round(float(t[z]-t[h]),3),net=np.round(loc[-1],2).tolist(),
                    maximum=np.round(loc.max(axis=0),2).tolist(),minimum=np.round(loc.min(axis=0),2).tolist(),
                    max_mm=round(float(widths[h:release].max()),2),blocks=blocks,
                    trace=[[k+1,t[k],round(widths[k],2),int(amps[k]),*np.round(points[k]-points[h],2).tolist()] for k in sorted(set(steps))],
                    late_current=round(float(np.median(amps[max(h,z-14):release])),1))
        result.append(entry)
    train_stamps=np.load(cache/'stamps_ns.npy')
    elapsed=(train_stamps[at('pull10')]-train_stamps[at('close')])*1e-9
    return dict(runs=result,demo={k:quant(v) for k,v in demo.items()},demo_pull10_seconds=quant(elapsed),
                within_400=int(sum(elapsed<=.40)),within_800=int(sum(elapsed<=.80)),within_1568=int(sum(elapsed<=1.568)),
                fingerprints={p.name:digest(p) for p in [station/'i1_eef_ik.py',marks,cache/'state.npy',cache/'stamps_ns.npy',cache/'gripper_valid.npy']},
                axis=basis[0].tolist(),weights=[base['staged']['front']['sha256'],base['sha256']])

if __name__=='__main__' and len(sys.argv)==5:
    print(json.dumps(report(*map(Path,sys.argv[1:5])),ensure_ascii=False,indent=2))
