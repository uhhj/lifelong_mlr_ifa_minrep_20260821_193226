"""Recompute seven B3 attempts from archived logs, paired images and nominal forward kinematics."""
import sys, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
if 'a' not in globals():
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'piper_b3_obs55_e03_field_20261214'))
    import four as a
cv2.setNumThreads(1)
def r(x):return round(float(x),3)
def seam(img):
    # Projected brown interior, before the beige drawer rim. Fixed overhead view only.
    widths=[]
    for x in (300,310,320):
        g=np.median(img[64:135,x-3:x+4],1)
        d=g[:,2]-g[:,0]
        for cut in (24,27,30):
            idx=np.where(d>cut)[0]
            widths.append(0 if not len(idx) else int(len(idx[:next((k+1 for k,j in enumerate(np.diff(idx)) if j>2),len(idx))])))
    return [int(np.percentile(widths,q)) for q in [10,50,90]]
def wrist(img):
    # Same dark-run detector as the earlier E03 wrist comparison.
    out=[]
    for y in (335,340,344):
        g=np.median(img[y-2:y+3,:],0)
        for cut in (55,65,75):
            s=cv2.morphologyEx((g<cut).astype(np.uint8)[None],cv2.MORPH_CLOSE,np.ones((1,8),np.uint8)).ravel()
            diff=np.diff(np.r_[0,s,0].astype(int))
            bars=[(l,h) for l,h in zip(np.where(diff>0)[0],np.where(diff<0)[0]) if 300<=l and h<=492 and 23<=h-l<=76]
            if bars:
                l,h=max(bars,key=lambda v:v[1]-v[0])
                out.append((l+h)/2)
    return [len(out),*a.vec([min(out),np.median(out),max(out)])] if out else None
def evaluate(station):
    a.setup(station)
    profiles=a.read(station/'profiles.json')
    base='B3-Drawer-J35-OBS55-P0-E03-'
    logs=station.parent/'policy_runs'
    result=[]
    for mm,id0 in [(15,x) for x in ['151624','151756','151930','152027']]+[(12,x) for x in ['153359','153606','153656']]:
        key=base+str(mm)+'-20261214'
        f,=logs.glob('20261214_'+id0+'_*_'+key+'.jsonl')
        ev,b,c=a.get(f)
        assert ev[0]['policy']==profiles[key]
        assert ev[-1]['event']=='end'
        assert len(b)==len(c) and all(len(v['window'])==8 for v in c)
        n=len(b)
        plans=[v['plan'] for v in c]
        widths=np.array([v['q'][6] for v in b])
        current=np.array([v['gripper_at_image']['current_ma'] for v in b])
        pos=a.p3([v['q'] for v in b])
        raw=a.p3([v['ode_raw_target'] for v in b])
        goal=[v['pika_target_mm'] for v in b]
        assert all(g==(mm if p['jaw_intent'] in ('CLOSE','HOLD') else 55) for p,g in zip(plans,goal))
        stamp=np.array([(v['stamp']-b[0]['stamp'])/1e9 for v in b])
        edges=[i for i,g in enumerate(goal) if i==0 or g!=goal[i-1]]
        writes=[[i+1,v['pika_17_dispatch']['sent_mm']] for i,v in enumerate(b) if v['pika_write_sent']]
        assert writes==[[i+1,goal[i]] for i in edges]
        shots=[]
        cameras={}
        for role in ['external','wrist']:
            frames=[v for v in a.rows(f.with_suffix('')/f'camera_timing_{role}.jsonl') if v['kind']=='frame' and c[0]['cameras'][role]['host_monotonic_ns']<=v['host_monotonic_ns']<=c[-1]['cameras'][role]['host_monotonic_ns']]
            cameras[role]=[[r((y['host_monotonic_ns']-b[0]['stamp'])*1e-9),y['device_frame_counter']-x['device_frame_counter']] for x,y in zip(frames,frames[1:]) if y['device_frame_counter']!=x['device_frame_counter']+1]
        replan=[[i+1,r(stamp[i]),r(1e3*(stamp[i]-stamp[i-1]))] for i,p in enumerate(plans) if 'real_window_recovery' in p]
        scores=[];bands=[];image_hash=hashlib.sha256()
        for v in b:
            path=f.with_suffix('')/v['images']['scene']
            content=path.read_bytes()
            image_hash.update(hashlib.sha256(content).digest())
            image=cv2.imdecode(np.frombuffer(content,dtype=np.uint8),cv2.IMREAD_COLOR)
            assert image.shape==(480,1280,3)
            scores.append(seam(image))
            bands.append(wrist(cv2.cvtColor(image[:,640:],cv2.COLOR_BGR2GRAY)))
        def rec(i):
            if i is None:return None
            return [i+1,r(stamp[i]),r(widths[i]),int(current[i]),a.vec(pos[i]),scores[i],bands[i],plans[i]['policy_stage'],plans[i]['jaw_intent']]
        for j,s in enumerate(edges):
            if goal[s]==55:continue
            rel=edges[j+1] if j+1<len(edges) else n
            end=min(rel,n-1)
            h=next((i for i in range(s,rel) if widths[i]<=32),None)
            low=min(range(s,rel),key=lambda i:widths[i])
            write_delay=(b[s]['pika_17_dispatch']['usb_written_ns']-b[s]['stamp'])/1e6
            shot=dict(step=s+1,steps=rel-s,close=rec(s),low=rec(low),open=rec(rel) if rel<n else None,
                      tight=rec(h),delay_ms=r(write_delay),peak_abs_ma=int(max(abs(current[s:rel]))))
            shots.append(shot)
            if h is None or rel-s<5:continue
            def first(i0,p,limit=rel):return next((i for i in range(i0,limit) if p(i)),None)
            w5=first(h,lambda i:pos[i,0]-pos[h,0]>=5)
            near=first(h,lambda i:widths[i]<=mm+.3)
            wait=first(h,lambda i:widths[i]>32 and i+2<n and min(widths[i:i+3])>32,n)
            trough=min(range(h,end+1),key=lambda i:pos[i,0])
            peak=max(range(h,end+1),key=lambda i:pos[i,0])
            visible=first(h,lambda i:scores[i][1]>=4 and min(z[1] for z in scores[i:i+3])>=4,min(n,rel+12))
            best=max(range(h,min(n,rel+12)),key=lambda i:scores[i][1])
            shot.update(walk5=rec(w5),near=rec(near),reopened=rec(wait),lowest_out=rec(trough),most_out=rec(peak),
                        dt5=r(stamp[w5]-stamp[h]) if w5 is not None else None,dt_end=r(stamp[end]-stamp[h]),
                        net=a.vec(pos[end]-pos[h]),tight_to_open_s=r(stamp[wait]-stamp[h]) if wait is not None else None,
                        during_close=a.vec(pos[h]-pos[s]),gap_first=rec(visible),gap_max=rec(best))
            if rel<n:
                ii=next(i for i in range(rel+1) if plans[i]['chunk_stamp']==plans[rel]['chunk_stamp'])
                shot.update(open_pred=rec(ii),open_plan=plans[rel]['jaw_plan'],open_offset=plans[rel]['offset'],
                            open_raw_delta=a.vec(raw[rel]-pos[ii]),open_delay_ms=r((b[rel]['pika_17_dispatch']['usb_written_ns']-b[rel]['stamp'])/1e6))
        trace=[rec(i) for i in range(n) if i in edges or i==n-1 or i>=56 and (i%4==0 or 90<=i<=120 or mm==15 and id0=='151930' and 180<=i<=245)]
        result.append(dict(mm=mm,started=a.wall(ev[0],b[0]),ended=a.wall(ev[0],ev[-1]),seconds=r(stamp[-1]),steps=n,initial=rec(0),last=rec(n-1),
          log_sha256=a.digest(f),inputs_sha256=a.digest(f.with_suffix('')/'inputs.jsonl'),scene_digest=image_hash.hexdigest(),
          stop_feedback='已收到从臂 STOP 反馈' in ev[-1]['detail'],can_error='CAN 错误帧' in ev[-1]['detail'],
          changes=writes,commands=dict(Counter(goal)),recovery=replan,jumps=cameras,missing=sum(bool(x['missing_state_indices']) for x in plans),
          image_skew_ms=a.qtile([abs(x['skew_ns'])/1e6 for x in c]),shots=shots,trace=trace))
    return result
def matched(station,res):
    a.setup(station)
    def anchors(q,t,h,end):
        xyz,rot=a.fk(q[:,:6])
        xyz=xyz@a.mat
        items={}
        for dist in (5,20,40,60,80,100):
            i=next((j for j in range(h,end) if xyz[j,0]-xyz[h,0]>=dist),None)
            if i is None:continue
            angle=np.rad2deg(np.arccos(np.clip((np.trace(rot[i].T@rot[h])-1)/2,-1,1)))
            items[str(dist)]=[i+1,r(t[i]-t[h]),*a.vec(xyz[i]-xyz[h]),r(angle),r(q[i,6])]
        return items
    train=[m for m in a.read(a.b3/'variants/J/phase_marks.json') if m['split']=='train']
    q=np.load(a.data/'state.npy').astype(float)
    gap=np.load(a.data/'gap_after.npy')
    valid=np.load(a.data/'gripper_valid.npy')
    t=np.load(a.data/'stamps_ns.npy')*1e-9
    demos=[]
    for m in train:
        lo,hi=m['close'],m['release']
        h=next(j for j in range(lo,hi) if q[j,6]<=32 and valid[j])
        if gap[h-12:hi].any() or not valid[h:hi+1].all():continue
        demos.append(anchors(q[h:hi+1],t[h:hi+1],0,hi-h))
    assert len(train)==50 and len(demos)==44
    stats={}
    for key in ['5','20','40','60','80','100']:
        values=[row[key][1:] for row in demos if key in row]
        if values:stats[key]=dict(n=len(values),percentiles=a.qtile(values))
    logs=station.parent/'policy_runs'
    files={a.digest(p):p for p in logs.glob('20261214_15*_B3-Drawer-J35-OBS55-P0-E03-*-20261214.jsonl')}
    for group in res:
        f=files[group['log_sha256']]
        ev,b,c=a.get(f)
        t=np.array([(v['stamp']-b[0]['stamp'])/1e9 for v in b])
        q=np.array([v['q'] for v in b])
        group['stages']=[[i+1,v['plan']['policy_stage']] for i,v in enumerate(c) if i==0 or v['plan']['policy_stage']!=c[i-1]['plan']['policy_stage']]
        group['end_vs_last_ms']=r(1e-6*(ev[-1]['mono_ns']-b[-1]['mono_ns']))
        for shot in group['shots']:
            if 'net' not in shot:continue
            h=shot['tight'][0]-1
            end=shot['open'][0]-1 if shot.get('open') else len(b)
            shot['anchors']=anchors(q,t,h,end)
            shot['last_before_open']=dict(width=r(q[end-1,6]),current=b[end-1]['gripper_at_image']['current_ma'],step=end)
            shot['min_width_at_send']=r(min(v['measured_at_send'][6] for v in b[shot['step']-1:end]))
    return stats

def timing(station,res):
    logs=station.parent/'policy_runs'
    paths={a.digest(f):f for f in logs.glob('20261214_15*_B3-Drawer-J35-OBS55-P0-E03-*-20261214.jsonl')}
    for g in res:
        f=paths[g['log_sha256']]
        ev,b,c=a.get(f)
        assert g['steps']==len(c)
        def span(i):
            s=b[i];v=c[i];prev=b[i-1]
            plan=v['plan']
            return dict(step=i+1,stage=plan['policy_stage'],history=plan['prior_steps'],reason=plan['solve_reason'],
                intent=plan['jaw_intent'],window_overlap=len({z['cameras']['wrist']['sequence'] for z in v['window']}&{z['cameras']['wrist']['sequence'] for z in c[i-1]['window']}),
                same_execution=plan['execution']==c[i-1]['plan']['execution'],
                dt_image_ms=r((s['stamp']-prev['stamp'])/1e6),prediction_ms=r((v['predicted_ns']-v['stamp'])/1e6),
                post_prediction_ms=r((s['send_started_ns']-v['predicted_ns'])/1e6),
                to_dispatch_ms=r((s['send_started_ns']-s['stamp'])/1e6),dispatch_ms=r((s['send_finished_ns']-s['send_started_ns'])/1e6),
                dt_send_ms=r((s['send_started_ns']-prev['send_started_ns'])/1e6))
        seq=[span(i) for i in range(1,len(b))]
        g['timing']=dict(max_post_ms=max(v['post_prediction_ms'] for v in seq),max_send_gap_ms=max(v['dt_send_ms'] for v in seq),
            reasons=Counter(v['reason'] for v in seq if v['reason']),
            post_median_ms=r(np.median([v['post_prediction_ms'] for v in seq])),
            detail=[v for v in seq if v['dt_image_ms']>90 or v['to_dispatch_ms']>90 or v['reason']=='window_changed' or v['dt_send_ms']>90])
        if g['started']=='15:19:47':
            times={}
            for cam in ['wrist','external']:
                lo,hi=[c[i]['cameras'][cam]['host_monotonic_ns'] for i in (129,130)]
                values=[s['device_frame_counter'] for s in a.rows(f.with_suffix('')/('camera_timing_'+cam+'.jsonl')) if s.get('kind')=='frame' and lo<=s['host_monotonic_ns']<=hi]
                times[cam]=[len(values),values[-1]-values[0],max(np.diff(values)).item()]
            g['timing']['cameras']=times
    return {n:a.digest(station/n) for n in ['i1_policy.py','b3_state5_policy.py','runner.py','reacquire.py']}

if __name__=='__main__':
    station=Path(sys.argv[1])
    res=evaluate(station)
    ref=matched(station,res)
    hashes=timing(station,res)
    print(json.dumps(dict(series=res,reference=ref,sources=hashes),ensure_ascii=False))
