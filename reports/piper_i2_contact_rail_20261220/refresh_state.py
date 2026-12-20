"""Short response with new state histories. Observed pixels and aperture are fixed."""
from separate_lag import *
from recent_frames import *
from local_axes import LOCAL,AXES,convert
from short_response import LAGS,displacement
from memory_replay import bounded_i1_target,blend_target,coordinated,TargetGuardFault

def coding(mode):
    return {**AXES,**LOCAL}.get(mode,(mode,None))
class MotionReplay:
    def __init__(self):
        self.m=I2Ready(profile())
        self.mapper={}
        self.head=model().policy_head
        self.base=copy.deepcopy(self.head)
    def use(self,name):
        if name=='rail':
            self.head.load_state_dict(self.base.state_dict())
            mode='original'
        else:
            ck=checkpoint(name)
            self.head.load_state_dict(ck['model'])
            mode=ck['mode']
        enc,self.chart=coding(mode)
        self.mode=enc
        if enc not in self.mapper:
            graph=NowMotion(self.m.core,[enc])
            graph.build()
            self.mapper[enc]=graph
        self.graph=self.mapper[enc]
    def predict(self,v,q):
        # One native graph replay per new history. No batching changes the
        # mixture choice relative to the archived single-observation backend.
        values=[]
        for a,b in zip(v.split(1),q.split(1)):
            self.m.core.obs.copy_(b)
            self.m.core.visual.copy_(a)
            values.append(self.graph.collect())
        z=torch.cat(values).cpu()
        qs=numpy(q[:,-1,:6]).astype('f')
        new=readout(self.head,z,dict(q=torch.tensor(qs),p=torch.zeros(len(z),7,dtype=torch.float64)))
        out=numpy(new['p'])[:,:6]
        if self.chart is not None:
            out=qs.astype(float)+convert(qs.astype(float),out-qs.astype(float),self.chart)
        return out,numpy(new['component']),z

class Record:
    def __init__(self,i,window):
        self.i=i
        self.windows=window
        rec=Recorded(i)
        self.b=b=Trace(rec.sent,window['gripped'])
        raw=frozen(i)
        self.v=raw['v'].cuda()
        self.q=raw['q'].cuda()
        stamp=np.array([[a['stamp']for a in r['window']]for r in rec.records],dtype=np.int64)
        assert (stamp[:,-1]==b.stamp).all() and (np.diff(stamp,axis=1)>0).all()
        self.look=np.searchsorted(b.t,stamp[:,:,None]-LAGS*1_000_000,side='right')-1
        assert np.array_equal(self.look[:,-1],b.look[0])
        assert abs(numpy(self.q)[:,-1,:6]-b.q).max()<.0001
        self.cached={}
    def use(self,name):
        if name not in self.cached:
            self.cached[name]=previous_cache('centered',self.i) if name=='rail' else cached(name,self.i)
        return self.cached[name]

def roll(model,rec,ar,w,label,steps,once=False):
    # Model the incremental effect of replacing the old commands only. For
    # each state slot, combine preceding commands at its OWN image time.
    b=rec.b
    ix=b.windows(steps,rec.windows[label])
    if once:ix=ix[:1]
    assert len(ix)>0
    idx=np.arange(len(ix));ok=np.ones(len(ix),bool)
    dq=np.zeros((len(ix),steps,6))
    previous=b.u[ix-1]
    m=b.m[ix]
    effects=[];ts=[]
    flags=[];shift=[]
    def altered(look,filter,h):
        # Supports either 1 or 8 historical taps per sequence.
        r=look.shape
        z=look.reshape(len(ix),-1,len(LAGS))-ix[:,None,None]
        assert z.max()<h
        s=np.where((z>=0)[...,None],dq[idx[:,None,None],np.maximum(z,0)],0.)
        return (s*filter).sum(2).reshape(*r[:-1],6)
    valid=None
    for h in range(steps):
        now=ix+h
        history=rec.q[now].clone()
        d=altered(rec.look[now],w[0],h)
        history[:,:,:6]+=gpu(d).float()
        q=b.q[now]+d[:,-1]
        req,k,z=model.predict(rec.v[now],history)
        cached_p=numpy(ar['p'])[now,:6]
        if h==0:
            assert not d.any() and torch.equal(z,ar['z'][now])
            err=float(np.max(abs(req-cached_p)))
            assert err<1.e-10,(rec.i,model.mode,err)
            assert np.array_equal(k,numpy(ar['component'])[now])
        flags.append(k!=numpy(ar['component'])[now])
        shift.append(norm(displacement(q+cached_p-b.q[now],req)))
        u=[]
        for j,row in enumerate(now):
            actual=b.rows[row]['measured_at_send']
            dt=(b.t[row]-b.t[row-1])/1.e9
            last=previous[j].tolist()+[b.rows[row-1]['sent'][6]]
            target=req[j].tolist()+[float(ar['p'][row,6])]
            obs=m[j].tolist()+[actual[6]]
            camera=q[j].tolist()+[b.rows[row]['q'][6]]
            try:
                arm=bounded_i1_target(target,obs,last,dt,b3_tracking=True,arm_only=True)
            except (TargetGuardFault,ValueError):
                ok[j]=False
                u.append(previous[j])
                continue
            u.append(coordinated(last,blend_target(target,last,arm,0.),camera,target,0.))
        previous=np.array(u)[:,:6]
        dq[:,h]=previous-b.u[now]
        m=b.m[now+1]+altered(b.look[1][now+1],w[1],h+1)
        effects.append(displacement(b.m[ix],m));ts.append(displacement(b.u[ix-1],previous))
    return dict(ok=ok,measured=effects[-1],command=ts[-1],path=np.stack(effects,axis=1),
        sent=np.stack(ts,axis=1),flip=np.stack(flags,1),drift=np.stack(shift,1),start=ix,
        duration=(b.t[ix+steps]-b.t[ix])/1.e6)

def combine_rows(rows):
    cat=lambda tag:np.concatenate([x[tag]for x in rows])
    ok=cat('ok')
    assert ok.all()
    return dict(n=len(ok),usable=int(ok.sum()),measured=describe(cat('measured')[ok]),command=describe(cat('command')[ok]),
         altered=int(cat('flip').sum()),actions=cat('flip').size,drift=rnd(np.percentile(cat('drift'),[50,95,100])),
         t_ms=rnd(np.percentile(cat('duration'),[5,50,95])))
def direct(obj):
    def display(a):
        return dict(first=rnd(a[0]),last=rnd(a[-1]),low=rnd(a.min(0)),high=rnd(a.max(0)))
    return dict(time_ms=rnd(obj['duration'][0]),ok=bool(obj['ok'][0]),sensor=display(obj['path'][0]),command=display(obj['sent'][0]))
@torch.inference_mode()
def run(names,short):
    prep()
    w,_=kernel(samples('train'))
    ctl=MotionReplay()
    records=[Record(i,g['windows'])for i,g in enumerate(priv('centered_comparison_private')['profiles'])]
    for name in names:
        ctl.use(name)
        rows={}
        for i,rec in enumerate(records):
            if short and i!=3:continue
            old=rec.use(name)
            rows[i]=roll(ctl,rec,old,w,'gripped',6)
            print(name,i,combine_rows([rows[i]])['measured'],flush=True)
        rec=records[3]
        e=roll(ctl,rec,rec.use(name),w,'slip',6)
        if short:
            print('slip',name,combine_rows([e]),direct(e),flush=True)
            continue
        d=dict(hold=combine_rows([rows[i]for i in range(5)]),trials=[combine_rows([rows[i]])for i in range(6)],
            empty=combine_rows([e]),onset=direct(e),reference=combine_rows([rows[5]]),code=sha(Path(__file__)),
            at=clock(),station_ok=clean())
        assert d['station_ok']
        save(name+'_updated',d)
        print('hold',d['hold']['measured'],'empty',d['empty']['measured'],flush=True)
    print('PASS',flush=True)
if __name__=='__main__':
    run([a for a in sys.argv[1:] if a!='--smoke'],'--smoke'in sys.argv)
