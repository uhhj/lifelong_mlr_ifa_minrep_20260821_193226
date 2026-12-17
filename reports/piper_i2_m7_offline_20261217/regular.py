"""Soft phase-aligned regression from training demonstrations. Offline only."""
from paired7 import *
from bus import TargetGuardFault
def fit():
    samples=[m for m in marks if m['split']=='train']
    assert len(samples)==50
    pivots=np.stack([landmarks(m) for m in samples])
    pivots[:,-1]-=1
    knots=np.rint(np.median(pivots-pivots[:,:1],axis=0)).astype(int)
    tt=np.arange(knots[-1]+1)
    seq=[]
    for p in pivots:
        t=np.interp(tt,knots,p)
        k=np.arange(p[0],p[-1]+1)
        seq.append(np.stack([np.interp(t,k,state[k,i])for i in range(6)],1))
    B=np.exp(-.5*((tt[:,None]-tt[None,::4])/4)**2)
    B/=B.sum(1,keepdims=True)
    weights=np.linalg.solve(B.T@B+.001*np.eye(B.shape[1]),B.T@np.mean(seq,axis=0))
    ref=B@weights
    np.savez(D/'ref7.npz',ref=ref,knots=knots,weights=weights)
    return ref,knots
def mix(q,clock,ratio,rate,ref):
    t=clock*rate+np.arange(1,9)+4
    y=np.stack([np.interp(t,np.arange(len(ref)),v) for v in ref.T],1)
    return (1-ratio)*q+ratio*y
def clock7(d,w):
    return np.cumsum(w*d['dt']*30)
@torch.inference_mode()
def roll(net,d,gain,ratio,rate,ref):
    if int(d['release'])==0:
        u=0
        v=d['q'][:,6]
        w=np.maximum.accumulate(np.clip((v-v[0])/max(1e-6,55.-v[0]),0.,1.))
    else:u,w=post_info(d)
    t=d['t']
    if u==len(t):return dict(changed=False)
    q=d['q'].copy();p=d['sent'].copy();steps=d['starts'];angles=[]
    begin=steps[np.searchsorted(steps,u)]
    clock=clock7(d,w)
    flags=[];end=len(t)
    for h,(i,j)in enumerate(blocks(d)):
        if i<begin:continue
        ob=q[i].astype('f')
        rows=d['states'][h].copy()
        if i>begin:
            count=min(i-begin,8)
            rows[-count:,:6]=q[i-count+1:i+1,:6]
        m=memory(fk(q[u:i+1,:6])[0])[-1:]
        val,aux=expert(net,d['im'][h:h+1],repair(rows)[None],m,ob[None])
        target8=mix(val[0],clock[i],ratio,rate,ref)
        for l in range(i,j):
            row=d['raw'][l].copy()
            row[:6]+=w[i]*(target8[d['offset'][l]]-row[:6])
            measured=q[l].copy()
            measured[6]=d['meas'][l,6]
            try:target=native(row,q[l],p[l-1] if l else d['init'],measured,d['dt'][l],d['weight'][i])
            except TargetGuardFault:
                end=l;flags.append(int(l));break
            p[l,:6]=target
            angles.append(np.rad2deg(row[4]))
            if l+1<len(t):
                q[l+1,:6]=q[l,:6]+gain*(p[l,:6]-q[l,:6])
        if flags:break
    x=fk(q[u:end,:6])[0]
    rise=arc(x)
    return dict(changed=True,n=len(x),guard=flags,travel=rise[0],before=rise[1],after=rise[2],raw5max=f(max(angles)),lift=f(x[:,2].max()),low_z=f(x[:,2].min()),peak_y=f(x[:,1].max()),
        max_step=f(np.max(abs(np.diff(p[u:end,:6],axis=0)))*180/np.pi))
def pairedmix(z,net,ratio,rate,ref):
    u,w=post_info(z)
    clock=clock7(z,w)
    raw=z['raw'].copy()
    ix=np.flatnonzero(z['starts']>=u)
    if len(ix):
        starts=z['starts'][ix]
        hist=np.stack([repair(z['states'][j]) for j in ix])
        memory_now=memory(fk(z['q'][u:,:6])[0])[starts-u]
        chunks,stage=expert(net,z['im'][ix],hist,memory_now,z['q'][starts])
        for (i,end),chunk in zip(list(blocks(z))[ix[0]:],chunks):
            chunk=mix(chunk,clock[i],ratio,rate,ref)
            raw[i:end,:6]+=w[i]*(chunk[z['offset'][i:end]]-raw[i:end,:6])
    assert np.array_equal(raw[:u],z['raw'][:u])
    assert np.array_equal(raw[:,6],z['raw'][:,6])
    return raw

def record(m):
    u,l,j,k,b=landmarks(m)
    n=b-u
    q=state[u:b].astype(float)
    ss=np.arange(0,n,8)
    h=state[u+ss[:,None]+np.arange(-7,1)].astype(float)
    im=rgbview(images[u-7:b])[ss[:,None]+[0,4,7]]
    y=state[u+np.minimum(np.arange(n)+1,n-1)].astype(float);y[:,6]=55.
    x=fk(q[:,:6])[0]
    truth=arc(x)
    # Synthetic validation only, a measured prefix approximates the M6 handoff.
    # A demonstration encoder can report a signed gap, unlike Pika USB.
    # Model inputs stay exact. The synthetic arm-only dispatcher uses an
    # unsigned physical gap. Archived robot dispatches are never converted.
    packet=q.copy();packet[:,6]=abs(packet[:,6])
    return dict(t=np.arange(n)/30,q=q,raw=y,sent=y,meas=packet,init=q[0],release=0,
        dt=np.full(n,1/30),im=im,states=h,starts=ss,offset=np.arange(n)%8,weight=np.zeros(n),
        truth=truth,height=x[:,2].max(),low=x[:,2].min())
def err(r,d):
    e=lambda a,b: np.linalg.norm(np.subtract(a,b))
    t=d['truth']
    return f((e(r['before'],t[1])+e(r['after'],t[2])+abs(r['lift']-d['height'])+abs(r['low_z']-d['low']))/4)
def evaluate7(net,ref,split,ratio,rate):
    scores=[]
    for m in marks:
        if m['split']==split:
            d=record(m)
            r=roll(net,d,.26,ratio,rate,ref)
            scores.append(err(r,d))
    return dict(ratio=ratio,rate=rate,errors=scores,mean=f(np.mean(scores)))
def main():
    ref,knots=fit()
    net=restored('meas')
    grid=[]
    for a,v in [(0,1)]+[(a,v)for v in [1.,.85,1.15] for a in [.2,.5,.75]]:
        report=evaluate7(net,ref,'val',a,v)
        print(report,flush=True)
        grid.append(report)
    win=min(grid,key=lambda item:item['mean'])
    args=win['ratio'],win['rate']
    model=dict(validation=grid,chosen=win,knots=knots.tolist(),sha=sha(D/'ref7.npz'))
    put('fit7.json',model)
    model.update(test=[evaluate7(net,ref,'test',*a) for a in [(0,1),args]])
    put('fit7.json',model)
    out=[]
    for k in range(1,10):
        z=dict(np.load(D/f'field_{k}.npz'))
        raw=pairedmix(z,net,*args,ref)
        result=dict(paired=score(z,raw))
        for g in [.26,.4]:
            result[str(g)]=roll(net,z,g,*args,ref)
        out.append(result)
        print(k,result['0.26'],flush=True)
        put('regular.json',out)
if __name__=='__main__':main()
