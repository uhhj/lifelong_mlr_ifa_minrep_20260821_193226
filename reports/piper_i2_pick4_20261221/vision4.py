"""Causal per-frame features for the fourth stage. Pixel colors are RGB from the 192 x 144 input."""
import numpy as np
import cv2
def top(rgb):
    r,g,b=rgb[49:97,36:91].astype('f').transpose(2,0,1)
    mask=((r-b>17)&(r>g+3)&(g>b+5)&(r>62)).astype('uint8')
    _,_,comp,pts=cv2.connectedComponentsWithStats(mask,8)
    choices=[(n,x+36,y+49)for (_,_,wi,he,n),(x,y)in zip(comp[1:],pts[1:])if 22<n<=300 and wi<20 and he<21]
    return max(choices)[1:] if choices else (np.nan,np.nan)
def wrist(rgb):
    r,g,b=rgb[52:,18:175].astype('f').transpose(2,0,1)
    m=((r-b>14)&(r>g-2)&(g>b+5)&(r>34)).astype(np.uint8)
    a=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((4,4),np.uint8)),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,bb,cents=cv2.connectedComponentsWithStats(a,8)
    candidates=[]
    for k in range(1,n):
        x,y,w,h,v=map(int,bb[k]);u,l=cents[k]+[18,52]
        if not (110<v<4200 and 9<=w<=88 and 7<=h<=75):continue
        density=v/(w*h)
        priority=v*density**.5*np.exp(-.5*(((u-106)/70)**2+((l-107)/60)**2))
        candidates.append([priority,u,l,w,h,v,density,x+18,y+52])
    best=max(candidates)[1:]if candidates else [106.,117.,0,0,0,0,106.,117.]
    patch=m[40:,42:132]
    mass=np.array([patch[:,j:j+15].mean()for j in range(0,90,15)]+[patch[k:k+13].mean()for k in range(0,52,13)])
    return np.array([*best,*mass],np.float32)
def goal_uv(seq,norm):
    z=np.array([top(x) for x in seq])
    good=z[np.isfinite(z).all(axis=1)]
    return np.median(good,axis=0)if len(good)else norm['uv']
def xy(uv,norm):
    return np.c_[np.ones(len(uv)),np.asarray(uv)-[75.,72.]]@norm['beta']
def current_target(frame,initial,norm):
    # Frame-local detection plus the causal start estimate, both passed to the model.
    u=np.array(top(frame))
    ok=np.isfinite(u).all()
    return np.r_[initial,u if ok else initial,float(ok)].astype('f')
