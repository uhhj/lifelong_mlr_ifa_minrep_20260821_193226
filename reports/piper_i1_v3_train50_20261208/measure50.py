"""Generate per-episode offline features on the frozen training split only."""
from pathlib import Path
import hashlib,json,sys,numpy as np,cv2
run,station=map(Path,sys.argv[1:3])
sys.path.insert(0,str(run/'code'))
import evaluate as ev
from evaluate_v3 import wrist_left
cv2.setNumThreads(1)
cache=run/'cache'
read=lambda p:json.loads(p.read_bytes())
load=lambda key:np.load(cache/(key+'.npy'),allow_pickle=False,mmap_mode='r')
meta=read(cache/'metadata.json')
startup=read(cache/'startup.json')
cam=read(station/'wrist_camera.json')
q,a,im,valid,gap,idx=map(load,['state','command','images','gripper_valid','gap_after','train'])
assert len(idx)==10243 and hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()==meta['index_sha256']['train']
def locate(i):
    rgb=np.ascontiguousarray(im[i,1].transpose(1,2,0))
    mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(7,36,42),(32,244,235))
    mask[:50]=0;mask[:,:20]=0;mask[:,172:]=0
    n,_,s,c=cv2.connectedComponentsWithStats(mask)
    if n<2:return None
    k=1+s[1:,4].argmax()
    x,y,w,h,area=s[k]
    if not(25<=w<=45 and 25<=h<=45 and area>500):return None
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    l=np.flatnonzero(g[115,:100]<38);r=np.flatnonzero(g[115,110:]<38)
    mid=(l[-1]+r[0]+110)/2 if len(l) and len(r) and 48<=r[0]+110-l[-1]<=95 else None
    return (float(c[k,0]),mid)
def measure(j,e):
    lo,hi=e['start'],e['stop']
    ss=slice(lo,hi)
    evs=ev.grip_events(a[ss,6],valid[ss],gap[ss])
    end=lo+evs['close']
    pos=[p for i in range(lo,lo+12) if (p:=ev.wood_center(im[i,0])) is not None]
    xy=np.median(pos,axis=0).round(3).tolist() if len(pos)>=4 else None
    tracked={i:locate(i) for i in range(lo,end)}
    def err(i):
        v=tracked.get(i)
        return None if not v or v[1] is None else v[0]-v[1]
    def median(i):
        z=[err(k) for k in range(i-1,i+2)]
        return None if None in z else float(np.median(z))
    ids=idx[(idx>=lo)&(idx<hi)];assert len(ids)==e['windows']
    z=ev.pose_mm(q[ids,:6].astype(float))[:,2]
    hits=[];rare=[];left=[];drift=[];central=[]
    for i,h in zip(ids,z):
        i=int(i)
        if i>=end or q[i,6]<60:continue
        now,prev=tracked[i],tracked[i-7]
        if now and prev and 30<=h<=55:
            if now[0]<91:left.append(i)
            if now[0]<96 and now[0]-prev[0]<-5:rare.append(i)
            if now[0]<96 and now[0]-prev[0]<-10:drift.append(i)
        if i+8>=end or not (20<=h<=90) or gap[i-7:i+8].any():continue
        u,v=median(i),median(i+7)
        if u is None or v is None or q[i:i+9,6].min()<60:continue
        central.append(abs(u))
        if abs(u)<8 or abs(u)-abs(v)<4:continue
        axis=wrist_left(q[i,:6].astype(float),cam)
        def proj(x,y):
            return float((ev.pose_mm(x[:6].astype(float))-ev.pose_mm(y[:6].astype(float)))[:2]@axis)
        expert=proj(a[i+7],a[i-1]);actual=proj(q[i+7],q[i])
        if -np.sign(u)*expert>1 and -np.sign(u)*actual>1:
            hits.append([i,*np.round([u,v,expert,actual],3).tolist()])
    return dict(row=j,id=e['episode_id'],xy=xy,seen=len(pos),q0=np.degrees(q[lo,:6].astype(float)).round(3).tolist(),
                windows=len(ids),frames=hi-lo,first=int(startup[j]['status']=='eligible'),flags=int((~valid[ss]).sum()),close=evs['close'],
                rare=rare,left=left,drift=drift,hits=hits,n_usable=len(central),start_dx=err(lo),
                median_dx=round(float(np.median(central)),2) if central else None)
if __name__=='__main__':
    rows=[measure(j,e) for j,e in enumerate(meta['episodes']) if e['split']=='train']
    assert len(rows)==61
    print(json.dumps(rows,default=lambda x:x.item(),allow_nan=False))
