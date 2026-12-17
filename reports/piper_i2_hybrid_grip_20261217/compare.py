"""Offline replay of issued intentions, with the same windows as width_delta.
Run in the private width experiment directory. Prints counts, never commands."""
import numpy as np
import json,hashlib
from pathlib import Path

path=Path("widths_private.npz")
assert hashlib.sha256(path.read_bytes()).hexdigest()=="82ad9973e88871396980f7b15a9c3f5ecceec589b6a43f8c829c75edc4146448"
z=np.load(path)
names=['absolute','delta','hybrid','measured']

def decide(name,w,q,prev=True):
    if name=='measured':
        return np.where(q>=50,w>=50,w>q)
    out=[]
    for width,feedback in zip(w,q):
        if name=='absolute' or (name=='hybrid' and prev):
            prev=width>=50
        elif width!=feedback:
            prev=width>feedback
        out.append(prev)
    return np.array(out,bool)

def n(mask):return int(np.count_nonzero(mask))
def flips(mask):return n(np.diff(mask))
def longest(mask):
    return int(np.diff(np.flatnonzero(np.r_[True,~mask,True])).max()-1)
def seconds(t,k,mask):
    return round(float(t[k+int(mask.argmax())]-t[k]),3) if mask.any() else None
def release(x,t,j,rise,prev):
    u=np.r_[prev,x]
    reclose=n(u[:-1]&~u[1:])
    return dict(open=n(x),first=seconds(t,j,x),before=n(x[:rise]),longest=longest(x),
        first_span=0 if not x.any() else int(np.cumprod(x[x.argmax():]).sum()),
        reclose=reclose,flips=flips(u),last=bool(x[-1]),consecutive_before=longest(x[:rise]))
def trial(i,e,method):
    w=z[f'w{e}_{i}']
    q=z[f'q{i}'][:len(w)].astype(np.float32).astype(float)
    t=z[f't{i}'];g=z[f'g{i}']
    assert len(w)==len(q) and np.isfinite(w+q).all()
    op=decide(method,w,q)
    if method=='hybrid':
        assert np.array_equal(op,np.where(np.r_[True,op[:-1]],w>=50,w>q))
    k=int(np.flatnonzero(g==5)[0])
    first=lambda a:int(np.flatnonzero(~a)[0]) if (~a).any()else None
    res=dict(n=len(w),pre=k,early=n(~op[:k]),switch=flips(op[:k]),first_close=first(op),
             early_delay=round(float(t[first(op)]-t[k]),3)if first(op)!=None else None)
    if i<3:
        if i<2:res['contact']=n(op[k+18:k+48])
        return res
    k1,r1,k2,r2,k3=map(int,(np.flatnonzero(np.diff(g))+1)[:5])
    for tag,c,b,j in [('handle',k1,k1+18,r1),('cube',k2,k2+15,r2)]:
        f=z[f'f{e}_{i}_{j}']
        assert len(f)==45
        # Preserve the entire command prefix, including an opening just before j.
        held=decide(method,f,np.full(45,q[j]),op[j-1])
        assert np.array_equal(held,decide(method,np.r_[w[:j],f],np.r_[q[:j],np.full(45,q[j])])[j:])
        if method=='hybrid':
            assert np.array_equal(held,np.where(np.r_[op[j-1],held[:-1]],f>=50,f>q[j]))
        early=op[b:j]
        j0=int(np.flatnonzero(early)[0])+b if early.any()else None
        after=op[j:j+45]
        leads=[]
        for mm in [.25,.5,1.,2.]:
            idx=np.flatnonzero(q[j:j+45]-q[j]>=mm)
            stop=int(idx[0])if len(idx)else 45
            leads.append(n(held[:stop]))
            if mm==1.:rise=stop
        res[tag]=dict(examples=[[round(float(t[j+h]-t[j]),3),round(float(f[h]),3),int(held[h])] for h in range(0,len(f)) if i==3 and method=='hybrid' and held.any() and held.argmax()<=h<held.argmax()+4],hold=len(early),early=n(early),lead=round(float(t[j0]-t[j]),3)if j0!=None else None,
            core=n(early[:60] if tag=='handle' else early),fixed=release(held,t,j,rise,op[j-1]),
            actual=release(after,t,j,rise,op[j-1]),sensitivity=leads,rise=rise,
            prev_open=bool(op[j-1]),peak=round(float(f.max()),3),base=round(float(q[j]),3))
    return res
print(json.dumps({e:{name:[trial(i,e,name) for i in range(8)]for name in names}for e in [7,15]},allow_nan=False))
