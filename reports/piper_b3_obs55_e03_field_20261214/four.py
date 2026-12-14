"""Read-only B3 E03 archive analysis. Only completed field runs in this time range."""
import os,sys,json,hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
import numpy as np

def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(f):
    a=rows(f)
    b=[r for r in a if r.get('sent') and r.get('mode')=='execute']
    o={r["stamp"]:r for r in rows(f.with_suffix('')/'inputs.jsonl') if r["mode_at_query"]=='execute'}
    return a,b,[o[r['stamp']] for r in b]
def wall(e,r):
    return datetime.fromtimestamp((e['wall_ns']+r['mono_ns']-e['mono_ns'])/1e9,timezone(timedelta(hours=8))).strftime('%H:%M:%S')

def setup(station):
    global train,data,b3,sel,fk,mat,key
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    diag=station.parents[1]/'offline_diagnostics'
    train=diag/'b3_drawer_staged_20261213'
    data=diag/'b3_drawer_state4_20261209/cache'
    b3=diag/'b3_drawer_state5_20261213'
    key='B3-Drawer-J35-OBS55-P0-E03-20261214'
    sel=sorted(f for f in (station.parent/'policy_runs').glob('20261214_*_'+key+'.jsonl') if '20261214_143255'<=f.name[:15]<='20261214_143701')
    assert len(sel)==4
    x,y=read(train/'index.json')['data']['axis']
    mat=np.array([[x,-y,0],[y,x,0],[0,0,1]])
def p3(q):return fk(np.array(q)[:,:6])[0]@mat
def vec(q):return np.round(q,2).tolist()
def qtile(x):return vec(np.percentile(x,[10,50,90],axis=0))
def demos():
    marks=[m for m in read(b3/'variants/J/phase_marks.json') if m['split']=='train']
    q=np.load(data/'state.npy').astype(float)
    gap=np.load(data/'gap_after.npy')
    v=np.load(data/'gripper_valid.npy')
    t=np.load(data/'stamps_ns.npy')*1e-9
    pos=p3(q)
    out=[]
    for m in marks:
        c,r=m['close'],m['release']
        h=next((i for i in range(c,r) if q[i,6]<=32 and v[i]),None)
        if h is None:continue
        out.append(dict(h=h,c=c,r=r,m=m))
    assert len(marks)==50
    def delta(e,dt):
        h=e['h']
        r=e['r']
        z=h+int(np.argmin(abs(t[h:r]-t[h]-dt)))
        if abs(t[z]-t[h]-dt)>.021 or gap[h:z].any() or not v[z]:return None
        return pos[z]-pos[h]
    def matched(dt):
        d=np.array([a for e in out if (a:=delta(e,dt)) is not None])
        return dict(n=len(d),q=qtile(d),gt10=int(sum(d[:,0]>10)))
    m=[e for e in out if not gap[e['h']:e['r']].any() and v[e['h']] and v[e['r']]]
    summary=dict(n=len(out),valid_to_release=len(m),duration=qtile([t[e['r']]-t[e['h']] for e in m]),
        gapless_below1=int(sum(t[e['r']]-t[e['h']]<1. for e in m)),release_motion=qtile([pos[e['r']]-pos[e['h']] for e in m]),
        hold_width=qtile([q[e['m']['pull10'],6] for e in out]),pos_h=qtile([pos[e['h']] for e in out]),
        demo_h_to_pull10_s=qtile([t[e['m']['pull10']]-t[e['h']] for e in out]))
    return summary,matched
def analyze(station):
    setup(station)
    summary,matched=demos()
    results=[]
    for f in sel:
        ev,b,c=get(f)
        assert ev[0]['policy']==read(station/'profiles.json')[key]
        assert ev[-1]['outcome']=='aborted' and '现场结束执行' in ev[-1]['detail'] and '已收到从臂 STOP 反馈' in ev[-1]['detail']
        q=np.array([r['q'] for r in b])
        pos=p3(q)
        raw=p3([r['ode_raw_target'] for r in b])
        cmd=p3([r['sent'] for r in b])
        t=np.array([(r['stamp']-b[0]['stamp'])*1e-9 for r in b])
        tm=lambda j:round(float(t[j]),3)
        w=q[:,6]
        cur=np.array([r['gripper_at_image']['current_ma'] for r in b])
        plans=[r['plan'] for r in c]
        goal=[r['pika_target_mm'] for r in b]
        changes=[i for i,v in enumerate(goal) if i==0 or v!=goal[i-1]]
        start=changes[1]
        rel=changes[2] if len(changes)>2 else len(b)
        end=min(rel,len(b)-1)
        h=next(j for j in range(start,rel) if w[j]<=32)
        post=next(j for j,z in enumerate(plans) if z['policy_stage']=='post')
        assert all(goal[j]==(30 if z['jaw_intent'] in ('CLOSE','HOLD') else 55) for j,z in enumerate(plans))
        assert all(len(r['window'])==8 for r in c)
        writes=[[i+1,r['pika_17_dispatch']['sent_mm']] for i,r in enumerate(b) if r['pika_write_sent']]
        assert writes==[[i+1,goal[i]] for i in changes]
        intervals=[]
        for j in range(56,len(b)):
            z=plans[j]
            if not z['recomputed']:continue
            k=j
            while k+1<len(b) and plans[k+1]['chunk_stamp']==z['chunk_stamp']:k+=1
            intervals.append([j+1,k+1,''.join(p['jaw_intent'][0] for p in plans[j:k+1]),vec(raw[k]-pos[j]),vec(cmd[k]-pos[j]),vec(pos[min(k+1,len(b)-1)]-pos[j])])
        camera={}
        for role in ['external','wrist']:
            frames=[a for a in rows(f.with_suffix('')/f'camera_timing_{role}.jsonl') if a['kind']=='frame' and c[0]['cameras'][role]['host_monotonic_ns']<=a['host_monotonic_ns']<=c[-1]['cameras'][role]['host_monotonic_ns']]
            camera[role]=[[round((y['host_monotonic_ns']-b[0]['stamp'])*1e-9,3),y['device_frame_counter']-x['device_frame_counter']] for x,y in zip(frames,frames[1:]) if y['device_frame_counter']!=x['device_frame_counter']+1]
        recover=[[k+1,tm(k),round((t[k]-t[k-1])*1e3,2),r['solve_reason'],r['offset']] for k,r in enumerate(plans) if 'real_window_recovery' in r]
        dt=float(t[end]-t[h])
        hist=dict(start=wall(ev[0],b[0]),steps=len(b),duration=tm(-1),start_open=round(w[0],2),
            close=tm(start),post=tm(post),tight=tm(h),release=tm(rel) if rel<len(b) else None,
            tight_s=round(dt,3),min_mm=round(float(w.min()),2),min_after_retry=round(float(w[changes[3]:].min()),2) if len(changes)>3 else None,
            hold_abs_ma=qtile(abs(cur[h:rel])),changes=writes,step_h=h+1,
            when_closed=vec(pos[h]),start_to_close=vec(pos[start]-pos[0]),closing_delta=vec(pos[h]-pos[start]),
            tight_delta=vec(pos[end]-pos[h]),tight_max_out=round(float(max(pos[h:end+1,0])-pos[h,0]),2),
            tight_min_out=round(float(min(pos[h:end+1,0])-pos[h,0]),2),
            close_net=vec(pos[end]-pos[start]),after_release=vec(pos[-1]-pos[end]),
            matched=matched(dt),intents=Counter(r['jaw_intent'] for r in plans),blocks=intervals,
            camera=camera,recovery=recover,missing=sum(bool(p['missing_state_indices']) for p in plans),
            latency=qtile([(r['predicted_ns']-r['stamp'])/1e6 for r in c]),field_ended=True,stop_feedback=True,
            log_sha256=digest(f),inputs_sha256=digest(f.with_suffix('')/'inputs.jsonl'))
        results.append(hist)
    return dict(reference=summary,results=results)
if __name__=='__main__':print(json.dumps(analyze(Path(sys.argv[1]))))
