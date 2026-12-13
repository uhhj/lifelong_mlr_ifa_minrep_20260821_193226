from archives import *
from datetime import datetime
import cv2, struct
from bisect import bisect_left

def compare_frames():
    records = list(runs())
    imgs=[]
    proof=[]
    for p,e in records:
        start=next(r["mono_ns"] for r in e if r["event"]=="start")
        pr=[r for r in e if r.get("q") and r['event']=='prediction']
        batch=[]
        hashes=[]
        for sec in [-4,-2,-1,0]:
            r=min(pr,key=lambda r:abs(r["mono_ns"]-start-sec*1e9)) if sec else next(r for r in pr if r.get('sent'))
            path=p.with_suffix('')/r["images"]["scene"]
            img=cv2.imread(str(path))
            assert img.shape[:2]==(480,1280)
            batch.append((img,np.rad2deg(r['q'][:6])))
            hashes.append(sha(path))
        imgs.append(batch)
        proof.append(hashlib.sha256("".join(hashes).encode()).hexdigest())
    # The green indicator is on the gripper housing. Ignore finger aperture.
    def light(im):
        patch=im[:145,150:211,:].astype(float)
        b,g,r=cv2.split(patch)
        yy,xx=np.where((g-r>60)&(g-b>25)&(g>125))
        assert len(xx)>0
        return np.array([150+np.median(xx),np.median(yy)])
    def shift(a,b,x,y,w,h):
        patch=a[y:y+h,x:x+w]
        cl=max(0,x-90)
        ct=max(0,y-65)
        search=b[ct:y+h+65,cl:x+w+90]
        _,mx,_,(i,j)=cv2.minMaxLoc(cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED))
        return [cl+i-x,ct+j-y,round(mx,3)]
    stats=[]
    for k,frames in enumerate(imgs):
        cmp=[]
        for j,(b,axes) in enumerate(frames):
            a,q=imgs[2][j]
            cmp.append(dict(qmax=round(float(np.max(abs(axes-q))),3),
                          indicator=brief(light(b)),handle=shift(a,b,259,88,74,34),
                          wrist_handle=shift(a,b,807,316,71,55),wrist_tray=shift(a,b,939,100,103,113)))
        stats.append(dict(scene_digest=proof[k],observations=cmp))
    return stats

def read_bus():
    archive=root.parents[1]/'diagnostics/piper_passive_autoreconnect'
    trace=archive/'frames-00000408.bin'
    assert read(archive/'ready.json')['record_layout']=='<QQIBBH8s'
    assert sha(trace)=='7a17264b88640df8780735fd1d375b21d7208b8c65e563a0ccab5bb9a5ec1ee2'
    raw=list(struct.iter_unpack('<QQIBBH8s',trace.read_bytes()))
    status=[v for v in raw if v[2]==0x2a1]
    pairs=[]
    for cid in [0x2a5,0x2a6,0x2a7]:
        records=[v for v in raw if v[2]==cid]
        pairs.append(([v[0] for v in records],np.array([struct.unpack('>ii',r[6]) for r in records])/1000.))
    def angles(t):
        return np.concatenate([vs[bisect_left(ts,t)] for ts,vs in pairs])
    def clock(t):
        return datetime.fromtimestamp(t*1e-9).strftime('%H:%M:%S.%f')[:12]
    transitions=[]
    for i,r in enumerate(status):
        if not i or r[6][1]!=5 or status[i-1][6][1]==5:
            continue
        t=r[0]
        b,a=angles(t-40e6),angles(t+310e6)
        transitions.append(dict(at=clock(t),delta_deg=np.round(a-b,3).tolist(),
                            prior_span_change=round(float(abs(b-angles(t-300e6)).max()),4),
                            later_span_change=round(float(abs(a-angles(t+2e9)).max()),4)))
    t=next(r[0] for r in status if clock(r[0])=='21:18:47.137')
    def span(low,high):
        return np.concatenate([np.ptp(vs[bisect_left(ts,t+low*1e6):bisect_left(ts,t+high*1e6)],axis=0) for ts,vs in pairs])
    before=angles(t-40e6)
    after=angles(t+310e6)
    return dict(trace_sha=sha(trace),bounds=[clock(raw[0][0]),clock(raw[-1][0])],
                events=transitions,axis13_before=before[[0,2]].tolist(),axis13_after=after[[0,2]].tolist(),
                peak_to_peak_deg=[round(float(span(-300,-40).max()),4),round(float(span(310,3000).max()),4)])
print(json.dumps(dict(bus=read_bus(),initial=compare_frames())))
