"""Local reference field. Validate one-step and recursive quality together."""
from regular import *
from audit7 import continuity
def flow(chunk,q,t,ratio,rate,ref):
    x=fk(q[None])[0][0]
    idx=np.arange(len(ref))
    xyz=fk(ref)[0]
    dist=((xyz-x)**2).sum(1)/(19**2)+((idx-t)/22)**2
    prob=np.exp(-.5*(dist-dist.min()))
    phase=idx@prob/prob.sum()
    # Follow local displacement with a soft pull to the demonstrations.
    # Alignment is based on current state and elapsed time; no future frames.
    query=phase+np.r_[0,np.arange(1,9)+1.5]
    path=np.stack([np.interp(query,idx,j)for j in ref.T],1)
    return (1-ratio)*chunk+ratio*(q+(path[1:]-path[0])+rate*(path[0]-q))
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
        target8=flow(val[0],q[i,:6],clock[i],ratio,rate,ref)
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
    return dict(**continuity(x,t[u:end]),changed=True,n=len(x),guard=flags,travel=rise[0],before=rise[1],after=rise[2],raw5max=f(max(angles)),lift=f(x[:,2].max()),low_z=f(x[:,2].min()),peak_y=f(x[:,1].max()),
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
            chunk=flow(chunk,z["q"][i,:6],clock[i],ratio,rate,ref)
            raw[i:end,:6]+=w[i]*(chunk[z['offset'][i:end]]-raw[i:end,:6])
    assert np.array_equal(raw[:u],z['raw'][:u])
    assert np.array_equal(raw[:,6],z['raw'][:,6])
    return raw

def evaluate7(net,ref,split,ratio,rate):
    scores=[]
    for m in marks:
        if m['split']==split:
            d=record(m)
            r=roll(net,d,.26,ratio,rate,ref)
            scores.append(err(r,d))
    return dict(ratio=ratio,rate=rate,errors=scores,mean=f(np.mean(scores)))
def local(net,split,ref):
    rows={m['rank']:record(m)for m in marks if m['split']==split}
    data=dict(np.load(D/(split+'.npz')))
    ids=np.arange(0,len(data['ix']),5)
    q=data['q'][ids]
    x,r=fk(q)
    raw=evaluate(net,pack(split))[1].cpu().numpy()[ids]
    rel=np.concatenate([40*raw[:,:,:3]@r,.18*raw[:,:,3:]],axis=2)
    chunks=[solve(v,a) for v,a in zip(q,rel)]
    times=[]
    for h in ids:
        v=rows[data['rank'][h]]['q'][:,6]
        opening=np.maximum.accumulate(np.clip((v-v[0])/max(1e-6,55.-v[0]),0.,1.))
        j=data['ix'][h]-data['landmark'][h,0]
        times.append(opening[:j+1].sum())
    def calc(a,b):
        joint=[flow(ch,v,t,a,b,ref) for ch,v,t in zip(chunks,q,times)]
        out=relative(x,r,np.array(joint))
        return f(np.linalg.norm((out-data['meas'][ids])[:,:,:3]*40,axis=2).mean())
    return calc
def main():
    net=restored('meas')
    ref=np.load(D/'ref7.npz')['ref']
    fn=local(net,'val',ref)
    rows=[]
    for a,b in [(0,0)]+[(a,b)for a in [.35,.6,.8]for b in [.15,.35,.65]]:
        r=evaluate7(net,ref,'val',a,b)
        r['local']=fn(a,b)
        r['joint_score']=f(r['mean']+2*r['local'])
        rows.append(r)
        print(a,b,r['local'],r['mean'],r['joint_score'],flush=True)
    win=min(rows,key=lambda r:r['joint_score'])
    a,b=win['ratio'],win['rate']
    data=dict(grid=rows,chosen=win,test=evaluate7(net,ref,'test',a,b),runs=[])
    put('flow.json',data)
    for k in range(1,10):
        z=dict(np.load(D/f'field_{k}.npz'))
        raw=pairedmix(z,net,a,b,ref)
        item=dict(paired=score(z,raw))
        for g in [.26,.4]:item[str(g)]=roll(net,z,g,a,b,ref)
        data['runs'].append(item)
        put('flow.json',data)
        print(k,item['0.26'].get('travel'),flush=True)
if __name__=='__main__':main()
