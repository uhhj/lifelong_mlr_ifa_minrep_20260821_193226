"""Arm-only offline adapter. No live buses, no change to M6 jaw or timing."""
from policy import *
from baseline7 import native
from i2_m6 import repair
def arc(x):
    j=int(np.argmax(x[:,1]-np.minimum.accumulate(x[:,1])))
    i=int(np.argmin(x[:j+1,1]))
    return [round(float(x[j,1]-x[i,1]),2),field(x[i]),field(x[j])]
def f(v):return round(float(v),4)
def post_info(z):
    q=z['q'];t=z['t'];n=len(t)
    u=int(z['release'])
    w=np.zeros(n)
    if u<n:
        start=float(np.median(q[u-2:u+1,6]))
        # Continuous interpolation from M6 to M7 as the jaws move apart.
        # No delay, block or change to any command edge.
        w[u:]=np.maximum.accumulate(np.clip((q[u:,6]-start)/max(1e-6,55.-start),0.,1.))
    return u,w
def encode(qs,h):
    x=fk(qs[:,:,:6])[0]
    return obs(qs,x,h)
@torch.inference_mode()
def expert(net,im,qs,h,q):
    ob=encode(qs,h)
    out,info,_,_=net(torch.from_numpy(im).to(device),torch.as_tensor(ob,dtype=torch.float32,device=device))
    raw=out.cpu().numpy().astype(float)
    x,r=fk(q[:,:6])
    rel=np.concatenate([40*raw[:,:,:3]@r,.18*raw[:,:,3:]],axis=2)
    chunks=np.stack([solve(row[:6],y) for row,y in zip(q,rel)])
    return chunks,info.cpu().numpy()
def blocks(z):
    return zip(z['starts'],np.r_[z['starts'][1:],len(z['t'])])
def replay(z,net):
    u,w=post_info(z)
    raw=z['raw'].copy()
    ix=np.flatnonzero(z['starts']>=u)
    if len(ix):
        starts=z['starts'][ix]
        hist=np.stack([repair(z['states'][j]) for j in ix])
        memory_now=memory(fk(z['q'][u:,:6])[0])[starts-u]
        chunks,stage=expert(net,z['im'][ix],hist,memory_now,z['q'][starts])
        for (i,end),chunk in zip(list(blocks(z))[ix[0]:],chunks):
            raw[i:end,:6]+=w[i]*(chunk[z['offset'][i:end]]-raw[i:end,:6])
    assert np.array_equal(raw[:u],z['raw'][:u])
    assert np.array_equal(raw[:,6],z['raw'][:,6])
    return raw
def dispatch(z,raw):
    # Anchor each single step at the real previous command. A multi-step
    # imagined command chain must not be mixed with divergent real feedback.
    sent=z['sent'].copy()
    for i in np.flatnonzero((raw!=z['raw']).any(1)):
        sent[i,:6]=native(raw[i],z['q'][i],z['sent'][i-1],z['meas'][i],z['dt'][i],z['weight'][i])
    return sent
def score(z,raw):
    u,w=post_info(z)
    prev=np.vstack([z['init'],z['sent'][:-1]])
    sent=dispatch(z,raw)
    assert np.array_equal(sent[:u],z['sent'][:u]) and np.array_equal(sent[:,6],z['sent'][:,6])
    t=z['t']
    if u==len(t):return None
    x=fk(z['q'][:,:6])[0]
    y=fk(raw[:,:6])[0]-x
    a=fk(sent[:,:6])[0]-fk(prev[:,:6])[0]
    g=next(i for i in range(u,len(t)) if z['q'][i,6]>=50)
    at=t-t[g]
    def trend(mask,axis,sign):
        if not np.any(mask):return None
        return dict(n=int(mask.sum()),pred_ok=int((sign*y[mask,axis]>0).sum()),step_ok=int((sign*a[mask,axis]>0).sum()),
            mean_mm=f(np.mean(sign*y[mask,axis])),step_mm=f(np.mean(sign*a[mask,axis])))
    # Early movement and reach for the outside. In the push zone, +Y is
    # evaluated separately, even if the arm initially withdrew too early.
    pick=(at>=0)&(at<.65)
    align=(at>=.65)&(at<2.0)
    push=(at>=1.5)&(x[:,1]<160)&(x[:,2]<105)
    high=(at>=0)
    return dict(lift=trend(pick,2,1),align=trend(align,1,-1),push=trend(push,1,1),
        raw_J5max=f(np.rad2deg(raw[high,4].max())),n75=int(np.sum(np.abs(np.rad2deg(raw[high,4]))>75)),
        max_delta_deg=f(np.max(abs(np.rad2deg(sent[high,:6]-prev[high,:6])))))
def main():
    names=['cmd','meas']
    models={name:restored(name)for name in names}
    res=[]
    for k,f0 in enumerate(F,1):
        z=dict(np.load(D/f'field_{k}.npz'))
        item=dict(k=k,t=ref6[k-1]['time'],steps=len(z['t']),release=int(z['release']),inside=ref6[k-1]['block_inside'])
        item['M6']=score(z,z['raw'])
        for name in names:
            raw=replay(z,models[name])
            item[name]=score(z,raw)
        res.append(item)
        put('paired.json',res)
        print(k,flush=True)
if __name__=='__main__':main()
