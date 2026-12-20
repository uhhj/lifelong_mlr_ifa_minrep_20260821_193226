"""Paired multi-step simulation. Images and gripper measurements stay recorded.
Update every arm-state history tap using command age at that observation.
"""
from motion_core import *
from response_model import LAGS,response
from context_contact import advance,apply,correction
from candidate import final
def view(i):
    k=slices(i);spans={a:b for a,b in k.items()if a in ('near','closing','gripped','slip','miss')}
    if i!=1:
        edge=k['approach'][1]
        spans['handover']=[edge-6,edge+7]
    return spans
def starts(n,v,H):
    lookup={key:np.arange(a,min(b-H+1,n-H))for key,(a,b)in v.items()}
    ix=np.unique(np.concatenate(list(lookup.values())))
    return ix,{k:np.isin(ix,a)for k,a in lookup.items()if len(a)}
class Trial:
    def __init__(self,i,spans,H):
        self.i=i
        self.b=b=archive(i)
        self.logs={k:arr(v)for k,v in b.items()if k not in ['x','visual','stage']}
        self.v=b['visual'].cuda()
        self.obs=arr(b['x'][:,-56:]).reshape(-1,8,7)
        self.ts=self.logs['send_ns'];self.u=self.logs['recorded'][:,:6]
        self.m=self.logs['meas'][:,:6];self.q=self.logs['q'][:,:6]
        self.stamp=self.logs['h']
        assert np.array_equal(self.stamp[:,-1],self.logs['stamp'])
        self.H=H;self.ix,self.segment=starts(len(self.q),spans,H)
        self.look=[]
        for j,times in enumerate([self.stamp,self.ts]):
            z=np.searchsorted(self.ts,times[...,None]-LAGS*1000000,side='right')-1
            assert z[self.ix].min()>=0
            self.look.append(z)
def roll(b,name,expert,head,kernel,raw,mode):
    ix=b.ix
    old='new'if name=='refined'else'old'
    sid=f'{b.i}_{old}_'
    prev=arr(raw[sid+'before'])[ix]
    logged=arr(raw[sid+'w'])
    active=np.r_[False,handover(logged)[:-1]][ix]
    state=go(prev)
    H=b.H;N=len(ix)
    du=np.zeros((N,H,6));ok=np.ones(N,bool)
    prior=b.u[ix-1];m=b.m[ix]
    moves=[];sent=[];codes=[];arms=[];errors=0
    def gap(when,weights,h):
        shape=when.shape
        at=when.reshape(N,-1,len(LAGS))-ix[:,None,None]
        assert at.max()<h
        change=du[np.arange(N)[:,None,None],np.maximum(at,0)]
        return (np.where((at>=0)[...,None],change,0.)*weights).sum(2).reshape(*shape[:-1],6)
    def predict(j,h):
        now=ix+h
        z=b.look[j][now]
        inc=gap(z,kernel[j],h)
        if mode=='paired':return inc
        assert mode=='anchored'
        if j==1:
            y=b.m[ix]+((b.u[z]-b.u[b.look[j][ix]])*kernel[j]).sum(-2)
            return inc+y-b.m[now]
        y=b.q[ix,None]+((b.u[z]-b.u[b.look[j][ix,-1,None]])*kernel[j]).sum(-2)
        return np.where((b.stamp[now]>b.stamp[ix,-1:])[...,None],inc+y-b.obs[now,:,:6],0.)
    for h in range(H):
        now=ix+h
        shift=predict(0,h)
        hist=b.obs[now].copy()
        hist[:,:,:6]+=shift.astype('f')
        cap=b.q[now]+shift[:,-1]
        st,su,x,f=expert.renew(b.b,now,hist,b.v[now])
        x=go(x);f=go(f);t=go(b.b['t'][now])
        with torch.jit.optimized_execution(False):
            _,route,z=expert.m.first.net(x,f,t,state)
        if old=='new':
            inc=correction(head.step(x,f),state)
            z=z.clone();z[:,0]+=inc
        code=apply(z.argmax(-1),state[:,0],route)
        state=advance(state,code,t,x[:,-1]*1000.)
        w=WIDTH[arr(code).astype(int)]
        if h==0:
            assert np.array_equal(w,logged[ix]),(b.i,name,'decision parity')
        active|=w==5.
        use=np.full(N,name=='sustain')if name in ['steady','sustain']else active.copy()
        req=np.where(use[:,None],su,st)
        u=[]
        for a,j in enumerate(now):
            last=prior[a].tolist()+[b.logs['previous'][j,6]]
            obs=m[a].tolist()+[b.logs['meas'][j,6]]
            query=cap[a].tolist()+[b.logs['q'][j,6]]
            try:value=project(req[a].tolist()+[w[a]],obs,last,b.logs['dt'][j],query)
            except (TargetGuardFault,ValueError):
                errors+=1;ok[a]=False;value=prior[a]
            u.append(value[:6])
        prior=np.array(u);du[:,h]=prior-b.u[now]
        m=b.m[now+1]+predict(1,h+1)
        moves.append(pos(m)-pos(b.m[ix]))
        sent.append(pos(prior)-pos(b.u[ix-1]))
        codes.append(w);arms.append(use)
    if mode=='paired' and ((b.i<2 and name=='sustain')or(2<=b.i<7 and name=='steady')):
        assert ok.all()and np.max(abs(du))<1.e-8,(b.i,name,np.max(abs(du)))
    out={key:np.stack(val,1)for key,val in dict(path=moves,sent=sent,code=codes,route=arms).items()}
    out.update(ok=ok,start=ix,duration=(b.ts[ix+H]-b.ts[ix])*1.e-6)
    return out
def merge(raw,idx):
    v=raw['path'][idx];code=raw['code'][idx]
    if not len(v):return dict(n=0)
    return dict(n=len(v),measured=stat(v[:,-1]),first3=stat(v[:,2]),
       command=stat(raw['sent'][idx,-1]),duration=np.percentile(raw['duration'][idx],[10,50,90]).round(3),
       down_path=int((v[:,:,2].min(1)<-2).sum()),closed6=int((code==5).all(1).sum()),
       out_closed=int(((v[:,-1,1]<-2)&(code==5).all(1)).sum()),any_close=int((code==5).any(1).sum()),
       used_sustain=int(raw['route'][idx].all(1).sum()))
def combined(group,sel):
    a={}
    for name in ARMS:
        p=[r[name]for r,k in group if k==sel]
        db={key:np.concatenate([v[key] for v in p])for key in p[0]}
        a[name]=merge(db,db['ok'])
    return a
@torch.inference_mode()
def run(mode='paired',debug=False):
    seed();meta=audit()
    w=response();expert=Experts();m=final()
    f=read(D/'final_fixed.json')
    assert f['raw']==sha(D/'final_fixed_private.pt') and f['selected']==read(D/'final_pick.json')['pick']
    raw=load(D/'final_fixed_private.pt')
    ls=[];dataset={};pool=[];timer=time.time()
    for i in range(1 if debug else 8):
        spans=view(i)
        if mode=='anchored':spans={k:v for k,v in spans.items()if k in ('near','handover','gripped')}
        tr=Trial(i,spans,6)
        results={};original={}
        for name in ARMS:
            r=roll(tr,name,expert,m,w,raw,mode)
            original[name]=r
            for k,v in r.items():dataset[f'{i}_{name}_{k}']=torch.from_numpy(v)
        valid=np.stack([r['ok']for r in original.values()]).all(0)
        for key,mask in tr.segment.items():
            results[key]={key1:merge(r,mask&valid)for key1,r in original.items()}
            if key=='gripped'and i<7:
                pool.append(({a:{n:t[mask&valid] for n,t in b.items()}for a,b in original.items()},key))
        summary=dict(i=i,windows=len(valid),common=int(valid.sum()),segments=results,
            exceptions=[int((~original[n]['ok']).sum())for n in ARMS])
        ls.append(summary)
        print(i,len(valid),int(valid.sum()),[results['near'][x]['measured']['mean']for x in ARMS],round(time.time()-timer,2),flush=True)
    if not debug:
        info=dict(mode=mode,trials=ls,aggregate=combined(pool,'gripped'),sha=pack(mode+'_private.pt',dataset),
                  at=time.time(),peak_mib=torch.cuda.max_memory_reserved()/2**20)
        if mode=='paired':
            expected=read(BAL/'sustain_field.json')['dynamic']['hold']['measured']
            assert all(info['aggregate']['sustain']['measured'][k]==expected[k]for k in ('out','up','down','side','straight','push','n'))
        save(mode+'_roll.json',info)
    assert audit()==meta
    print('PASS',mode)
if __name__=='__main__':run(sys.argv[1],'--debug'in sys.argv)
