"""Read retained passive frames for resets. No socket or device operations."""
from pathlib import Path
import struct,json,sys,hashlib
import numpy as np
from collections import Counter
S=Path(sys.argv[1])
layout=struct.Struct('<QQIBBH8s')
root=S.parent.parent/'diagnostics/piper_passive_autoreconnect'
def read(st):
    f,=(S.parent/'policy_runs').glob(st+'_*I2-*.jsonl')
    a=[json.loads(x)for x in f.open('rb') if x.strip()]
    return next(v['mono_ns']for v in a if v['event']=='start'),a[-1]['mono_ns']
def summarize():
    begin,end=read('20261220_211928')
    b2,e2=read('20261220_212020')
    part=root/'frames-00000749.bin'
    raw=part.read_bytes()
    src=hashlib.sha256(raw).hexdigest()
    assert src=='573e52486a15f1621456773a02e7749e0a6442b9ca58082c1f894820229f11d1'
    a=[(m,c,v.hex())for _,m,c,_,_,_,v in layout.iter_unpack(raw) if begin-1.e9<=m<=e2+1.e9]
    assert a[0][0]<=begin and a[-1][0]>=e2
    q=[]
    for i in [0x2a5,0x2a6,0x2a7]:
        q.append(np.array([[m,*struct.unpack('>ii',bytes.fromhex(v))]for m,c,v in a if c==i]))
    t=q[0][:,0]
    def near(k):
        j=np.searchsorted(k[:,0],t)
        return k[np.clip(j,0,len(k)-1),1:]
    j=np.column_stack([near(x) if i else x[:,1:] for i,x in enumerate(q)])/1000.
    # Bidirectional comparison against the nearest position packets while at rest.
    qf=[];angles=[];moving=[]
    for i in range(6):
        z=np.array([[m,*struct.unpack('>hHi',bytes.fromhex(v))]for m,c,v in a if c==0x251+i])
        angles.append(np.rad2deg(near(z)[:,2]/1000.))
    angles=np.stack(angles,axis=1)
    runs=[]
    for v in [begin,b2]:
        n=(t>=v-5.e8)&(t<v)
        runs.append(dict(n=int(n.sum()),mean=np.mean(j[n],0).tolist(),spread=np.ptp(j[n],0).tolist(),fast_mean=angles[n].mean(0).tolist()))
    between=(t[1:]>=end)&(t[1:]<b2)
    dt=np.diff(t)/1.e6
    steps=np.diff(j,axis=0)
    k=np.argmax(abs(steps)*between[:,None],axis=0)
    states=[(m,v[:4])for m,c,v in a if c==0x2a1]
    trace=[[round((m-begin)/1.e9,3),v] for k,(m,v) in enumerate(states) if k==0 or v!=states[k-1][1]]
    summary=dict(file=src,start_s=(b2-begin)/1.e9,reset_s=(b2-end)/1.e9,
            errors=sum(bool(c&0x20000000) for _,c,_ in a),n=len(a),joint_n=len(t),steps=np.max(abs(steps[between]),0).tolist(),
            reset_dmax=float(dt[between].max()),all_dmax=float(dt.max()),stationary=runs,status=trace[:20],
            counts=[sum(c==i for _,c,_ in a)for i in range(0x2a5,0x2a8)],
            step_times=((t[k]-begin)/1.e9).round(3).tolist(),step_gaps=dt[k].tolist(),
            feedback_match_deg=np.max(abs(np.subtract(*[r['mean'] for r in runs]))).item(),
            high_rate_match_deg=np.max(abs(np.subtract(*[r['fast_mean'] for r in runs]))).item())
    active=[(start_ns,end_ns)for start_ns,end_ns in ((begin,end),(b2,e2))]
    getstatus=[(m,v)for m,c,v in a if c==0x2a1]
    bad=[(m,v)for m,v in getstatus if v[2:4]=='05']
    off=next(m for m,v in getstatus if m>bad[-1][0])
    interval=(off-bad[0][0])/1.e6
    last_stable=next(m for m,v in getstatus if m>off and v[:4]=='0100')
    def info(m):
        return [round(float(x),3)for x in j[np.argmin(abs(t-m))]]
    summary['incident']=dict(first_s=round((bad[0][0]-begin)/1.e9,6),duration_ms=round(interval,3),
        frames=len(bad),lag_s=round((bad[0][0]-end)/1.e9,6),until_next_s=round((b2-off)/1.e9,6),
        normal_before_next_s=round((b2-last_stable)/1.e9,6),
        status_histogram=dict(Counter(v[12:]for _,v in bad)),
        during=[sum(1 for m,v in bad if a0<=m<b0)for a0,b0 in active],
        mode_during=[dict(Counter(v[:4]for m,v in getstatus if a0<=m<b0))for a0,b0 in active],
        before_deg=info(bad[0][0]-1.e7),transient_deg=info(off+1.5e7),after_deg=info(off+3.5e8))
    summary['sdk_status_sha']=sha_sdk=hashlib.sha256((Path((S/'sdk_python').read_text().strip()).parents[1]/'lib/python3.10/site-packages/piper_sdk/piper_msgs/msg_v3/feedback/arm_feedback_status.py').read_bytes()).hexdigest()
    assert sha_sdk=='02f7e790842ce9a6e1ad077c51a79fa6db587fc67eae02ab4cb32ec9a3187955'
    ref=[(w,m,c,v)for w,m,c,_,_,_,v in layout.iter_unpack(raw) if begin-57.e9<m<e2 and c in [0x2a1,0x2a5,0x2a6,0x2a7]]
    import datetime
    status=[(w,m,v)for w,m,c,v in ref if c==0x2a1]
    events=[]
    for i,(w,m,v)in enumerate(status):
        if v[1]!=5 or (i and status[i-1][2][1]==5):continue
        until=next(j for j in range(i+1,len(status))if status[j][2][1]!=5)
        def pose(dt):
            result=[]
            for slot in (0x2a5,0x2a6,0x2a7):
                r=min((p for p in ref if p[2]==slot),key=lambda p:abs(p[1]-(m+dt*1000000)))
                result.extend([d/1000 for d in struct.unpack('>ii',r[3])])
            return result
        a0=pose(-10);b0=pose(700)
        events.append(dict(time=datetime.datetime.fromtimestamp(w/1.e9,datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='milliseconds'),
            frames=until-i,duration_ms=round((status[until][1]-m)/1.e6,3),lag_to_start_s=round(((begin if m<begin else b2)-m)/1.e9,3),
            before_deg=a0,during_deg=pose(95),after_deg=b0,delta_j1_deg=round(b0[0]-a0[0],3)))
    summary['pretrial']=events
    series=np.column_stack(((t-begin)/1.e9,j,angles))
    return dict(summary=summary,check=series[::100,:7].round(2).tolist())
if __name__=='__main__':print(json.dumps(summarize(),allow_nan=False))
