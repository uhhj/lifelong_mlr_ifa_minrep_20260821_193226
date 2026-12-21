"""Summarize strictly training-only human pull examples; secondary comparison uses holder events."""
import sys,json
from pathlib import Path
import numpy as np
def landmarks(cache,model,station):
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    def read(p):return json.loads(p.read_bytes())
    data=read(model/'anchors_train_private.json')
    train=[ep for ep in read(cache/'metadata.json')['episodes']if ep['split']=='train']
    assert len(train)==len(data)==50
    s,u,stamp,valid,skip=[np.load(cache/(k+'.npy'),mmap_mode='r')for k in ['state','command','stamps_ns','gripper_valid','gap_after']]
    p=fk(s[:,:6])[0]
    import torch
    frozen=torch.load(model/'frozen_train.pt',mmap=True,weights_only=True,map_location='cpu')
    edge=frozen['edges'].numpy().astype(int)
    out=[]
    for i,(a,e) in enumerate(zip(data,train)):
        c,lab=map(int,edge[i,:2])
        assert e['start']<=c<lab<e['stop']
        assert a is None or (a['c']==c and a['r']>=lab)
        raw=dict(label_seconds=round((int(stamp[lab])-int(stamp[c]))/1.e9,5),
          label_drop=round(p[c:lab,1].max()-p[lab,1],4),label_position=p[lab].round(4).tolist(),
          label_history=s[lab-7:lab+1,6].astype(float).round(4).tolist(),
          label_delta=np.round(p[lab]-p[lab-7],4).tolist(),label_goal=float(u[lab,6]),offset=None if a is None else a['r']-lab,
          label_valid=bool(valid[lab-7:lab+1].all() and not skip[lab-7:lab].any()))
        if a is None:
            out.append(dict(anchored=False,**raw))
            continue
        c,r,pk=a['c'],a['r'],a['peak']
        assert e['start']<=c<=pk<r<e['stop']
        assert valid[c] and valid[r] and u[c,6]<50 and u[r,6]>=50
        cut=r-1
        diff=p[pk,1]-p[cut,1]
        assert abs(diff-a['lift_mm'])<.1
        def elapsed(x,y):return round((int(stamp[y])-int(stamp[x]))/1e9,4)
        span=np.arange(c,r)
        localized=not skip[c:r].any() and valid[c:r+1].all()
        w=span[(s[span,6]>=5)&(s[span,6]<22)]
        plate=span[(s[span,6]>=5)&(s[span,6]<22)&(span>pk)]
        m=int(plate[-1]) if len(plate) else cut
        out.append(dict(anchored=True,**raw,width=s[r-8:r,6].astype(float).round(5).tolist(),delta8=np.round(p[r-1]-p[r-8],4).tolist(),width_r=float(s[r,6]),goal=u[r-8:r+1,6].astype(float).round(3).tolist(),clean=bool(localized),early=a['clean'],elapsed=elapsed(c,r),
           pull=elapsed(pk,r),drop=round(diff,3),release=p[cut].round(3).tolist(),load=float(a['loaded']),
           end_open=float(s[cut,6]),last_grip=p[m].round(3).tolist(),grip_time=elapsed(c,m),
           dy_300=round(p[cut-9,1]-p[cut,1],3),dz_300=round(p[cut,2]-p[cut-9,2],3)))
    return out
if __name__=='__main__':print(json.dumps(landmarks(*map(Path,sys.argv[1:]))))
