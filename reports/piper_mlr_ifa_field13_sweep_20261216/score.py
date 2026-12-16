"""Score fixed-input replay. Run beside replay.py with the console as cwd."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from audit import P, V, trial, elapsed, fk, centers, change, phase, read

D=Path(__file__).resolve().parent
# Visually labelled intervals, inclusive 0-based execution indices.
# +1: block at left of the jaw centre. -1: right, after the push in B1 run 2.
SIDE=[(6,0,42,1),(7,12,26,1),(11,0,16,1),(13,0,42,1),(7,36,55,-1)]
EP=[4,7,10,13,16,19,22,28,31,40]

def rd(x):
    return round(float(x),3)

def longest(mask,t):
    indices=np.flatnonzero(mask)
    if len(indices)==0:
        return [0,0.]
    breaks=(np.diff(indices)!=1)|(np.diff(t[indices])>.060)
    parts=np.split(indices,np.flatnonzero(breaks)+1)
    best=max(parts,key=lambda a:(len(a),t[a[-1]]-t[a[0]]))
    return [len(best),rd(t[best[-1]]-t[best[0]])]

def lateral(R):
    cam=json.loads((P/'wrist_camera.json').read_bytes())
    a=R@np.array(cam['R'])
    ray=a@np.array([35/cam['f'],135/cam['f'],1])
    vx=a[:,:2,0]-ray[:,:2]*(a[:,2,0]/ray[:,2])[:,None]
    return -vx/np.linalg.norm(vx,axis=1)[:,None]

def compare(i,data,y):
    task,q,s,t,z,R=data
    g=y[:,6]
    close=g<50
    arm=fk(y[:,:6])[0]-z
    speed=np.linalg.norm(arm[:,:2],axis=1)
    out=dict(id=i,task=task)
    left=(arm[:,:2]*lateral(R)).sum(axis=1)
    labels=[]
    for ii,a,b,side in SIDE:
        if i!=ii:
            continue
        d=left[a:b+1]*side
        labels.append(dict(sign=side,n=len(d),mean=rd(d.mean()),
                           correct=[int((d>m).sum()) for m in (0,.5,1)],
                           wrong=[int((d<-m).sum()) for m in (0,.5,1)]))
    out['side']=labels
    if i>=6:
        out['initial_left']=rd(left[:10].mean())
    if i<=5:
        j=change(s)[0]
        dt=t-t[j]
        before=(dt<=0)&(dt>=-.3)
        out['close']=dict(pre_hits=int(close[before].sum()),min_pre=rd(min(g[before])),
                          early=int(np.sum(close&(dt<-.3))))
        take=np.flatnonzero(close&(dt>=-.5))
        out['close']['lead_s']=rd(dt[take[0]]) if len(take) else None
        # Continuous outward pull along base -Y, with the binary target held closed.
        win=(dt>=.6)&(dt<=1.6)
        depth=-arm[:,1]
        later=(dt>=.6)
        strong=close&(depth>1)
        straight=strong&(depth>np.abs(arm[:,0]))
        # Predicted horizontal direction closer to outward than sideways.
        out['pull']=dict(straight=int(sum(win&straight)),straight_run=longest(straight&win,t),
                         closed_before=int(np.any(close&before)),strong_lateral=rd(abs(arm[win&strong,0]).mean()) if any(win&strong) else None,
                         strong_out=rd(depth[win&strong].mean()) if any(win&strong) else None,
                         n=int(win.sum()),closed=int(sum(win&close)),
                         count=[int(sum(win&close&(depth>m))) for m in (0,.5,1,2)],
                         inward=int(sum(win&close&(depth<-1))),
                         mean=rd(depth[win].mean()),side_abs=rd(abs(arm[win,0]).mean()),
                         longest=longest(strong&win,t),all_later=longest(strong&later,t),
                         count_later=int(sum(strong&later)),later_n=int(later.sum()),
                         all_mean=rd(depth[later].mean()),lost=int(sum(later&~close)))
    elif i not in (9,12):
        _,idx,_=phase(task,z,s,t)
        out['miss']=dict(any=int(close.sum()),within=int(close[idx].sum()),
                         min_raw=rd(g.min()),longest=longest(close,t))
    else:
        j=change(s)[0]
        dt=t-t[j]
        onset=np.flatnonzero((dt>=0)&(q[:,6]<68))[0]
        # Exclude any state after q fell below 68. The post-trigger 70 mm band
        # can still include a small mechanical response. Strict check ends at j.
        pre=(dt>=-.30)&(np.arange(len(t))<onset)
        before=pre&(dt<=0)
        early=dt<-.30
        out['close']=dict(before_hits=int(np.sum(close&before)),pre_hits=int(np.sum(close&pre)),
                          early=int(sum(close&early)),min_pre=rd(g[pre].min()),
                          longest=longest(close&pre,t))
        take=np.flatnonzero(close&pre)
        out['close']['lead_s']=rd(dt[take[0]]) if len(take) else None
        first=np.flatnonzero(close&(dt>=-.30))
        out['close']['first_feedback']=rd(q[first[0],6]) if len(first) else None
        out['close']['first_s']=rd(dt[first[0]]) if len(first) else None
        goal=centers[task][3:5]
        dist=np.linalg.norm(z[:,:2]-goal,axis=1)
        k=np.argmin(dist)
        dn=t-t[k]
        near=abs(dn)<=.3
        carry=(dn>=-1.0)&(dn<=-.55)
        after=(dn>=.10)&(dn<=.45)
        assert np.all(q[near|carry,6]<40)
        # Net local progress away from the median demonstration drop point.
        moved=np.linalg.norm(z[:,:2]+arm[:,:2]-goal,axis=1)-dist
        held=t>=t[np.flatnonzero(q[:,6]<40)[0]]
        out['transport']=dict(early=rd(speed[carry].mean()),near=rd(speed[near].mean()),
             drop_pct=rd(100*(1-speed[near].mean()/speed[carry].mean())),
             near_dx=rd(arm[near,0].mean()),near_dz=rd(arm[near,2].mean()),
             near_n=int(near.sum()),after_dx=rd(arm[after,0].mean()),
             after_err=rd(moved[after].mean()),after_n=int(sum(after)),away=int(sum(moved[after]>0)))
        out['release']=dict(n=int(near.sum()),opens=int(sum(~close&near)),
             longest=longest(~close&near,t),max_raw=rd(g[near].max()),max_held=rd(g[held].max()),
             early=int(sum(held&(dn<-.3)&~close)),late=int(sum(held&(dn>.3)&~close)),
             wide=int(sum((abs(dn)<=.5)&~close)))
    return out

"""Use unmodified feedback to quantify when a candidate first calls for closure."""
def b3_feedback(i,y):
    r,x,q,p,s,m,f=trial(i)
    j=change(s)[0]
    d=elapsed(x,r)-elapsed(x,r)[j]
    below=np.flatnonzero((d>=0)&(q[:,6]<54.5))
    k=int(below[0]) if len(below) else len(q)
    first=np.flatnonzero(y[:,6]<50)
    assert len(first)
    a=int(first[0])
    return dict(before_drop=bool(a<k),feedback_mm=rd(q[a,6]),offset_s=rd(d[a]))

def run():
    data=[]
    for i in range(1,14):
        r,x,q,p,s,m,f=trial(i)
        t=elapsed(x,r)
        z,R=fk(q[:,:6])
        data.append((r[0]['policy']['task'],q,s,t,z,R))
    result=[]
    inv=json.loads((V/'inventory.json').read_bytes())
    for ep in EP:
        check=D/('check_%03d.json'%ep)
        if not check.exists():
            continue
        meta=json.loads(check.read_bytes())
        assert meta['weights_sha256']==inv['checkpoints']['ep%03d.pt'%(ep-1)]
        src=D/('private_%03d.npz'%ep)
        assert hashlib.sha256(src.read_bytes()).hexdigest()==meta['output_sha256']
        saved=np.load(src)
        assert saved['spans'].tolist()==[len(a[1]) for a in data]
        pieces=np.split(saved['y'],np.cumsum(saved['spans'])[:-1])
        rows=[compare(i+1,d,y) for i,(d,y) in enumerate(zip(data,pieces))]
        for j in range(5):
            rows[j]['grip_onset']=b3_feedback(j+1,pieces[j])
        result.append(dict(meta=meta,rows=rows))
    return result

if __name__=='__main__':
    result=run()
    if '--complete' in sys.argv:
        assert len(result)==len(EP)
    print(json.dumps(result,allow_nan=False))
