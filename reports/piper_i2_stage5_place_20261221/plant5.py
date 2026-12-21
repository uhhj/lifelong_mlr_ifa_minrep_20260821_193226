"""Conditional kinematic sensitivity ONLY. Not a physics simulator and not a success estimator.
Use archived exogenous image/parent context, update proprioception with a simple lag model,
and apply the very same native bounded_target function, with no limit changes."""
from stream5 import *
def testsets(sp):
    if sp in ('val','test'):
        b=bank(sp)
        for e,v,x,ix in variant(sp):
            t=b['landmarks'][e]
            k=int(np.argmin(abs(b['j'][ix]-t[3])))
            yield e,v,x,k
    else:
        assert sp=='field'
        for e in range(3):
            b=cached(e)
            x=field_data(b)
            k=next(j for j in range(x['pick']+1,len(b['p']))if b['p'][j,6]==55)
            yield e,b,x,k
def collect(sp,presets,offset):
    sets=[]
    for e,v,x,k in testsets(sp):
        for name,a,lag,release in presets:
            if offset=='terminal':start=k
            elif offset=='air':start=x['pick']+np.argmax(x['hist'][x['pick']:k,2,2])
            elif offset=='blend':start=next(j for j in range(x['pick'],k)if v['blend'][j]>.89)
            elif offset=='lift':start=x['pick']+1
            else:start=k-int(offset)
            assert start>x['pick']
            sets.append(dict(e=e,x=x,v=v,dt=1./30,k=k,start=int(start),servo=a,lag=lag,name=name,release=release))
    return sets
def profile(s,width,delay):
    if isinstance(delay,float):
        return width+(55.-width)*np.clip((s-delay+.10)/.25,0.,1.)
    if delay is None:return width
    return np.interp(s,delay[0],delay[1])
class BatchFilter:
    # Batched form of adaptive5.Adaptive to make sensitivity checks cheap.
    def __init__(self,spec):
        from adaptive5 import basis
        self.b=basis(12);self.norm=np.array(spec['floor']);self.mix=spec['mix'];self.vel=spec['vel']
        self.a,self.c=np.asarray(spec['weights']);self.obs=self.terms=None
    def apply(self,q,v):
        if self.obs is None:
            self.obs=np.tile(q[:,None,:],(1,12,1))
            self.terms=np.tile(np.stack([q,v-q],axis=1)[:,None],(1,len(self.a),1,1))
        self.obs=np.concatenate([q[:,None],self.obs[:,:-1]],1)
        self.terms=np.concatenate([np.stack([q,v-q],axis=1)[:,None],self.terms[:,:-1]],1)
        m=self.terms
        y=np.einsum('j,ijk->ik',self.a,m[:,:,0])+np.einsum('j,ijk->ik',self.c,m[:,:,1])
        e=(abs(self.obs.transpose(0,2,1)@self.b.T)**2).mean(-1)
        f=(e/(e+self.norm+self.vel*(v-q)**2))**self.mix
        return v+(y-v)*f
def integrate(net,samples,steps=200,stability=True,estimator=None,filter_instance=None,combine_fn=None):
    n=len(samples);x=[r['x']for r in samples]
    gain=np.asarray([a['servo']for a in samples])
    lag=np.asarray([a['lag']for a in samples])
    start=np.array([a['start']for a in samples]);k=np.array([a['k']for a in samples])
    dt=np.array([a['dt']for a in samples])
    ep=np.arange(n)
    hist=np.stack([z['q'][i]for z,i in zip(x,start)])
    obs=np.concatenate([hist[:,:-1],np.tile(hist[:,[-1]],(1,steps+1,1))],1)
    last=hist[:,-1].copy();last[:,6]=30.
    prev=np.zeros(n,int)
    first=np.full(n,-1,int);old=np.full(n,34.)
    ref=np.stack([z['goal'][0]for z in x])
    # Replay the exogenous stream to the original request, then keep the view fixed there.
    # This makes zero visual progress a separate, reproducible challenge.
    report=[];fault={}
    a=BatchFilter(get('stability')['design']) if filter_instance is None else filter_instance
    for i in range(steps):
        f=np.minimum(start+i,k)
        u=np.stack([z['base'][j] for z,j in zip(x,f)])
        jx=np.stack([z['jaw'][j] for z,j in zip(x,f)])
        eye=np.stack([z['vis'][j]for z,j in zip(x,f)])
        idx=i+7-lag
        q=obs[ep,idx].copy()
        h=obs[ep[:,None],idx[:,None]+np.arange(-7,1)]
        if np.any(idx<7):
            h[idx<7]=obs[ep[:,None],np.maximum(idx[:,None]+np.arange(-7,1),0)][idx<7]
        p=travel(h)
        v=pack_input(p,h[:,:,6],ref,u,jx,prev,eye)
        d,c,pr=forward(net,v)
        if estimator is not None:d=estimator(net,h,ref,u,jx,prev,eye,pr)
        raw=decode(q[:,:6],d)
        if any(start<k):
            blend=np.array([s['v']['blend'][j]if s['v']['jointview'][j]else 1. for s,j in zip(samples,f)])
            # Preserve the frozen pick expert's differential contribution before fifth-stage takeover.
            inc=np.asarray([s['v']['p'][j,:6]-s['v']['core'][j]for s,j in zip(samples,f)])
            src=np.stack([s['v']['core'][j]for s,j in zip(samples,f)])
            trueq=np.stack([s['x']['q'][j,-1,:6]for s,j in zip(samples,f)])
            raw=raw*blend[:,None]+(q[:,:6]+src-trueq)*(1.-blend[:,None])+inc
        pred=a.apply(q[:,:6],raw)if stability else raw
        if combine_fn is not None:pred=combine_fn(pred,raw,pr)
        current=obs[:,i+7];qnext=obs[:,i+8]
        report.append(np.c_[pose(current[:,:6]),current[:,6],c,d[:,:3],q[:,6],pr])
        for r,s in enumerate(samples):
            if r in fault:
                qnext[r]=current[r];continue
            v=pred[r].tolist()+[MM[c[r]]]
            try:
                arm=bounded_i1_target(v,current[r].tolist(),last[r].tolist(),dt[r],b3_tracking=True,arm_only=True)
            except TargetGuardFault as exc:
                fault[r]=i;qnext[r]=current[r];continue
            qnext[r,:6]=current[r,:6]+gain[r]*(np.asarray(arm)-current[r,:6])
            last[r]=arm+[MM[c[r]]]
            if c[r]==1 and first[r]<0:
                first[r]=i;old[r]=current[r,6]
            if first[r]>=0 and c[r]==1:
                qnext[r,6]=profile((i+1-first[r])*dt[r],old[r],s['release'])
            elif first[r]<0:
                qnext[r,6]=x[r]['w'][f[r],-1]
            else:qnext[r,6]=current[r,6]
        prev=c
    arr=np.stack(report,1)
    return arr,fault
def analyze(s,r,fault=None):
    goal=s['x']['goal'][0];t=s['dt'];init=r[0,:3]
    if fault is not None:r=r[:fault]
    a=r[:,7]
    e=np.flatnonzero(a==1)
    x=dict(e=s['e'],preset=s['name'],fault=fault,start=s['start'],command=len(e)>0,
        initial_error=np.linalg.norm(init[:2]-goal[:2]),last_error=np.linalg.norm(r[-1,:2]-goal[:2])if len(r)else None)
    if len(e)==0:return x
    j=e[0];pos=r[j,:3]
    z=np.flatnonzero((r[:,6]>=50)&(np.arange(len(r))>=j))
    ix=z[0]if len(z)else len(r)
    b=r[j:ix+1];shift=b[:,:3]-pos
    dxy=np.linalg.norm(pos[:2]-goal[:2])
    early_close=np.any(a[j:ix]!=1)
    h=r[ix:min(len(r),ix+17),:3]
    x.update(at=j*t,xy=dxy,z=pos[2]-goal[2],pos=pos,wait_xy=np.max(np.linalg.norm(shift[:,:2],axis=1)),
         down=np.min(shift[:,2]),prelift=np.max(shift[:,2]),speed=np.linalg.norm(pos-r[max(0,j-3),:3]),
         reclose=bool(early_close),observed=bool(len(z)),up=(h[-1,2]-h[0,2])if len(h)>2 else None,
         total=(s['v']['t'][s['start']]+j*t))
    return x
def summary(reps):
    opened=[r for r in reps if r['command']]
    def per(k):return [r[k]for r in opened if r[k]is not None]
    v=dict(n=len(reps),fault=sum(r['fault'] is not None for r in reps),opened=len(opened),
       progress=sum(r['last_error'] is not None and r['last_error']<r['initial_error'] for r in reps),
       reacted=sum(r['observed']for r in opened),reclose=sum(r['reclose']for r in opened),
       centered=sum(r['xy']<=22 and abs(r['z'])<=22 for r in opened),
       drift=sum(r['wait_xy']>8 or r['down']< -6 or r['prelift']>6 for r in opened),
       raised=sum(w>=7 for w in per('up')))
    for k in ['xy','z','wait_xy','down','prelift','up','at','speed']:
        if per(k):v[k]=np.percentile(per(k),[10,50,90])
    return v
def measure(net,sets,steps=200):
    a,f=integrate(net,sets,steps)
    rows=[analyze(s,r,f.get(i))for i,(s,r)in enumerate(zip(sets,a))]
    return dict(summary=summary(rows),rows=rows)
def check():
    init()
    b=bank('val')
    data=collect('val',[('moderate',.46,1,1.0)],'air')
    for tag,j in [('glide',2100),('pair',2100),('taper',2400),('delay',300)]:
        net=load_net(tag,j)
        r=measure(net,data,195)
        out('motion_val_'+tag,r)
        emit(tag,[(k,y)for k,y in r['summary'].items()if isinstance(y,int)])
        emit([(z['e'],*[round(z[k],1)if z.get(k)!=None else None for k in ('xy','z','at','wait_xy','down','up','last_error')])for z in r['rows']])
if __name__=='__main__':check()
