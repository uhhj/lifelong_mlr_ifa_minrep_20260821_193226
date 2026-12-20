"""Causal six-step local sensitivity. Repeat without reusing the observed residual as a check.
Images, time and measured gripper opening are fixed. Not a contact or task simulator.
"""
from revised_field import *
from motion_core import Experts
from response_model import LAGS,response,calibration,samples
from parent import FrozenJaw
H=6
def spans_for(i,b):
    g=regions(i,b);c,t=g['closing'];e=g['low'][1]
    a=dict(close=(c,t),ramp=(t,t+H),handoff=(c,c+H),last=(t-H,t))
    if i==2:a.update(load=(136,143),slip=(140,146))
    if i<4:a.update(loss=(e,e+9))
    if i==4:a.update(load=(140,153),settled=(153,210))
    return a
def starts(n,v,H):
    lookup={key:np.arange(a,min(b-H+1,n-H))for key,(a,b)in v.items()}
    ix=np.unique(np.concatenate(list(lookup.values())))
    return ix,{k:np.isin(ix,a)for k,a in lookup.items()if len(a)}
class Trial:
    def __init__(self,i,spans,H):
        self.i=i
        self.b=b=field(i)
        b['stage']=b['f'];self.bands=bands(arr(b['wrist']))
        self.logs={k:arr(v)for k,v in b.items()if k not in ['x','visual','stage','wrist','f']}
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

@torch.inference_mode()
def roll(b,name,expert,controller,standard,kernel,cache,mode):
    ix=b.ix
    new=name=='contact'
    raw=cache['model'] if new else b.b
    state=to(raw['before'][ix])
    logged=arr(raw['code'])
    flags=to(cache['model']['flags'][ix])
    if not new:flags=flags[:,:2].contiguous()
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

        geo=to(measure(arr(x),b.bands[now]))
        x=to(x);f=to(f);t=to(b.b['t'][now])
        with torch.jit.optimized_execution(False):
            if new:
                state,_,_,flags,p,v,_=controller(x,f,t,state,flags,geo)
                req=joint(arr(flags[:,0]).astype(bool),arr(p),arr(v),arr(x),st,su)
            else:
                if name=='blend':
                    score=controller.m(geo,semantics(x),context(state,t,flags[:,1]))[0].softmax(1)
                state,_,_=standard(x,f,t,state)
                flags=torch.maximum(flags,torch.stack([(state[:,0]==0).float(),(state[:,0]==1).float()],1))
                if name=='immediate':act=su
                else:
                    weight=arr(score[:,ORIGINAL])
                    act=st+(su-st)*weight[:,None]
                req=np.where(arr(flags[:,0:1]).astype(bool),act,st)
        code=arr(state[:,0]).astype(int)
        w=WIDTH[code]
        if h==0:
            assert np.array_equal(code,logged[ix]),(b.i,name,'jaw',np.where(code!=logged[ix]))
            if name!='blend':
                delta=np.max(abs(pos(req)-pos(arr(cache['directions'][name])[ix])))
                assert delta<.02,(name,'single',delta)
        use=arr(flags[:,0])>0.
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

    if mode=='paired'and b.i<4 and name=='immediate':
        assert ok.all()and np.max(abs(du))<1.e-8,(b.i,name,np.max(abs(du)))
    out={key:np.stack(val,1)for key,val in dict(path=moves,sent=sent,code=codes,route=arms).items()}
    out.update(ok=ok,start=ix,duration=(b.ts[ix+H]-b.ts[ix])*1.e-6)
    return out
def summarize(b,v):
    result={}
    for k,mask in b.segment.items():
        j=mask&v['ok'];d=v['path'][j];s=v['sent'][j]
        if not j.any():
            result[k]=dict(total=int(mask.sum()),valid=0);continue
        result[k]=dict(total=int(mask.sum()),valid=int(j.sum()),ms=float(np.median(v['duration'][j]).round(2)),
            send=stats(s[:,-1]),estimate=stats(d[:,-1]),first3=stats(d[:,2]),
            closed=int(np.sum((v['code'][j]==5).all(1))),open=int(np.sum((v['code'][j]==55).any(1))))
    return result
def run(controller=None,prefix="r_"):
    seed();m=revised() if controller is None else controller;base=FrozenJaw().eval();e=Experts()
    h=response()
    ref=read(PRIOR/'response.json')
    assert calibration(samples('val'),h,H)==ref['held'][1]
    out=dict(cal=ref['held'][1],choices=[])
    for i in range(5):
        b=Trial(i,spans_for(i,field(i)),H);cache=decisions(i,prefix)
        result={}
        for mode in ['paired','anchored']:
            result[mode]={}
            for name in ['immediate','blend','contact']:
                z=roll(b,name,e,m,base,h,cache,mode)
                result[mode][name]=summarize(b,z)
            log(i,mode,[(key,a['close']['estimate']['mean'],a['ramp']['estimate']['mean'])for key,a in result[mode].items()])
        out['choices'].append(result);save((''if prefix=='r_'else prefix)+'sensitivity.json',out)
    audit();log('PASS',torch.cuda.max_memory_reserved()//2**20)
if __name__=='__main__':
    if 'held'in sys.argv:
        from held import Held
        seed();run(Held().eval(),'held_')
    elif 'separate'in sys.argv:
        from separate import Separate
        seed();run(Separate().eval(),'separate_')
    elif 'settle'in sys.argv:
        from settle import Settle
        seed();run(Settle().eval(),'settle_')
    elif 'split'in sys.argv:
        from split_context import SplitContext
        seed();run(SplitContext().eval(),'split_')
    elif 'ease' in sys.argv:
        from ease_fit import calibrated
        seed();run(calibrated(),'ease_')
    else:run()
