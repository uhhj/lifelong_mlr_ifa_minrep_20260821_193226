"""Demonstration landmarks used in supervised labels only. All observations are causal."""
from lab import *
def frames():
    return {k:np.load(C/(k+'.npy'),mmap_mode='r')for k in ('state','command','gripper_valid','gap_after','stamps_ns','images')}
def identify(ep,fk_xyz,b):
    a,end=ep['start'],ep['stop']
    u=b['command'][:,6];w=b['state'][:,6];t=b['stamps_ns']
    valid=np.flatnonzero(b['gripper_valid'][a:end])+a
    events=valid[1:][np.diff(u[valid]>=50)]
    c,r=map(int,events[:2]);assert c<r and u[c]<50<=u[r]
    y=fk_xyz[:,1]
    peak=c+int(np.argmax(y[c:r]))
    # First departure that has 4-frame and 9-frame evidence of a sustained pull.
    sec=np.arange(peak,r-10)
    onset=sec[(y[sec]-y[sec+4]>3)&(y[sec]-y[sec+9]>12)]
    if not len(onset):return None
    h=int(onset[0])
    early=np.arange(c,min(h+5,r))
    motion=np.flatnonzero((w[early]<23)&(w[early]>0))
    if not len(motion):return None
    l=int(early[motion[0]])
    low=np.arange(l,min(h+9,r))
    lock=low[(w[low]>6)&(w[low]<20)]
    if len(lock)<3:return None
    g=int(lock[0])
    turn=max(g,h)
    j0=max(peak,min(turn,(peak+g)//2+1))
    stop=min(turn+8,r-4)
    # Mask local supervised spans, not the whole demonstration. The arm phase is fitted
    # on valid pieces even if a disjoint gripper annotation is missing.
    clean=not b['gap_after'][c:stop].any() and b['gripper_valid'][c:stop+1].all()
    return dict(clean=bool(clean),c=c,r=r,peak=peak,touch=g,seat=j0,turn=turn,stable=stop,loaded=float(np.median(w[lock])),
       lift_mm=float(y[peak]-y[r-1]),x=float(fk_xyz[j0,0]),y=float(y[j0]),z=float(fk_xyz[j0,2]),
       time_ms=(int(t[g])-int(t[c]))/1e6)
def summary(sp):
    if sp=='test':assert (D/'selection.json').exists()
    b=frames()
    p=pos(b['state'][:,:6]);total=[]
    for a in read(C/'metadata.json')['episodes']:
        if a['split']==sp:total.append(identify(a,p,b))
    good=[e for e in total if e]
    info=dict(episodes=len(total),clean=sum(int(x["clean"])for x in good),anchored=len(good),span=np.percentile([[t['touch']-t['c'],t['turn']-t['c'],t['turn']-t['touch'],t['loaded'],t['x'],t['y'],t['z'],t['lift_mm'],t['time_ms']]for t in good],[10,50,90],axis=0).round(3))
    return total,info
if __name__=='__main__':
    for s in sys.argv[1:]:
        a,b=summary(s)
        log(s,b)
        save('anchors_'+s+'_private.json',a)
        save('anchors_'+s+'.json',b)
