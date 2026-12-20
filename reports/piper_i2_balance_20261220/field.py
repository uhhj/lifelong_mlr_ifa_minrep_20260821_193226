"""Paired offline replay, identical archived RGB and measured widths for every model.
Only the simulated joints and the commands feeding the response can change."""
from origin import *
from refresh_state import *
from rest_start import cold
from audit_pull import gains
from motion_history import describe
from short_response import forecast
import origin as src

def weights(name):
    if name=='aligned':
        return dict(name=name,step=1800,mode='base',model=load(FROZEN_DIR/'aligned_best.pt')['model'])
    p=DEST/(name+'_best.pt')
    run=result(name+'_done')
    assert run['weight']==sha(p) and run['baseline']==BASE_SHA and run['jaw']==JAW_HASH
    d=load(p)
    assert d['name']==name and d['mode']==run['config']['mode']
    assert d['base']==BASE_SHA and d['jaw']==JAW_HASH and d['step']==run['best']['step']
    return d

def inputs(z,q,mode):
    if mode=='base':return z
    from observation import condition
    return condition(z,q,mode)
def chart_output(net,z,ar):
    r=readout(net,z,ar)
    q=numpy(ar['q'])[:,:6].astype(float)
    r['p'][:,:6]=torch.tensor(q+change(q,numpy(r['p'])[:,:6]-q,'aligned'))
    return r
class Predict(MotionReplay):
    def __init__(self):
        super().__init__()
        self.head=source_model().policy_head
        self.mode='recent'
        self.graph=NowMotion(self.m.core,[self.mode])
        self.graph.build()
        self.options='base'
    def set(self,d):
        self.head.load_state_dict(d['model'],strict=True)
        self.options=d['mode']
    def predict(self,v,q):
        values=[]
        for a,b in zip(v.split(1),q.split(1)):
            self.m.core.obs.copy_(b)
            self.m.core.visual.copy_(a)
            values.append(self.graph.collect())
        z=torch.cat(values).cpu()
        z=inputs(z,q.cpu(),self.options)
        qs=q[:,-1,:6].float().cpu()
        out=chart_output(self.head,z,dict(q=qs,p=torch.zeros(len(qs),7,dtype=torch.float64)))
        return numpy(out['p'])[:,:6],numpy(out['component']),z

def observe(r,net):
    old=r.use('aligned')
    raw=inputs(old['z'],r.q.cpu(),net.options)
    ar=chart_output(net.head,raw,old)
    assert torch.equal(ar['logits'],old['logits']) and torch.equal(ar['p'][:,6],old['p'][:,6])
    return ar

def indicators(a):
    assert len(a)>0 and np.isfinite(a).all()
    x,y,z=a.T
    norm=np.linalg.norm(a,axis=1)
    return dict(n=len(a),up=int(sum(z>2.)),down=int(sum(z< -2.)),side=int(sum(abs(x)>2.)),out=int(sum(y< -2.)),
        push=int(sum(y>2.)),straight=int(sum((y< -2.)&(abs(x)<2.)&(abs(z)<2.))),
        mean=rnd(a.mean(0),5),absolute=rnd(abs(a).mean(0),5),peak=rnd(abs(a).max(0),5),
        min=rnd(a.min(0),5),max=rnd(a.max(0),5),p90=rnd(np.percentile(abs(a),90,axis=0),5),
        rms=rnd(np.sqrt(np.mean(a**2,axis=0)),5),avg_distance=rnd(norm.mean(),5))
def summary(arr,loc):
    return {k:indicators(v[loc])for k,v in arr.items()}
def consolidate(series):
    return {k:indicators(np.vstack([s[k]for s in series])) for k in series[0]}
def compare_raw(rec,i,a,reference):
    direct,prev=projected(rec,a)
    loop,fault=carried(rec,a)
    assert np.array_equal(direct[:len(loop),6],loop[:,6])
    assert set(direct[:,6])<={5,30,55}
    raw=cached('aligned',i)
    expected,_=projected(rec,raw)
    assert np.array_equal(direct[:,6],expected[:,6])
    arrays=[np.array([r[k]for r in rec.sent])for k in ['q','measured_at_send']]
    q,m=arrays
    p=numpy(a['p'])
    geom0=delta(q,p,0)
    v={'raw':geom0,'fixed':delta(m,direct,0),'carried':delta(m[:len(loop)],loop,0),'step':delta(prev,direct,0)}
    profile=val('aligned_series_private')['profiles'][i]
    sec=profile['windows']
    j=np.arange(*sec['approach'])
    g=gains(j,fk(q[:,:6])[0],geom0,reference)
    dxi=geom0-delta(q,numpy(raw['p']),0)
    g['mean_change']=rnd(norm(dxi[j]).mean(),5)
    g['p95_change']=rnd(np.percentile(norm(dxi[j]),95),5)
    g['max_change']=rnd(norm(dxi[j]).max(),5)
    ix=np.flatnonzero(np.diff(direct[:,6])!=0)+1
    r=dict(n=len(p),carried=len(loop),stop=fault,near=g,changes=ix,targets=direct[np.r_[0,ix],6],
           jaw=True,first_open=None,actual_first_open=None)
    sub={}
    for k in ['closing','gripped','slip','opening20','departing']:
        if k not in sec:continue
        lo,hi=sec[k]
        sub[k]={n:x[lo:hi]for n,x in v.items() if hi<=len(x)}
        if k=='opening20':
            r['actual_first_open']=lo
            opts=ix[(ix>sec['gripped'][0])&(direct[ix,6]==55)]
            if len(opts):
                a0=r['first_open']=int(opts[0])
                sub['before_pred']={n:x[a0-8:a0]for n,x in v.items() if a0<=len(x)}
            sub['before']={n:x[lo-8:lo]for n,x in v.items() if lo<=len(x)}
            sub['final']={n:x[lo-1:lo]for n,x in v.items() if lo<=len(x)}
    r['metrics']={k:{n:indicators(v)for n,v in d.items()}for k,d in sub.items()}
    turn=np.degrees(geom(q[:,:6],p[:,:6])[:,3:])
    l,h=sec['gripped']
    r['angular_held']=dict(mean=rnd(abs(turn[l:h]).mean(0)),peak=rnd(abs(turn[l:h]).max(0)))
    visuals=dict(raw=v['raw'],fixed=v['fixed'],carried=v['carried'],direct=direct[:,6],intent=p[:,6],
        obs=q[:,6],component=numpy(a['component']),tip=fk(q[:,:6])[0],angular=turn)
    return r,sub,visuals
def dynamic(r,net,a,w,what):
    e=roll(net,r,a,w,what,6)
    assert e['ok'].all()
    c=cold(r.b,a,w,r.windows[what],6)
    f=forecast(r.b,a,w,6,'anchored',r.windows[what])
    assert c['ok'].all() and f['ok'].all()
    out={k:e[k]for k in ['measured','command']}
    out.update(rest=c['measured'],fitted=f['measured'],fitted_command=f['command'],first3=e['path'][:,2],
      worst_z=np.stack([e['path'][:,:,0].min(1),e['path'][:,:,1].min(1),e['path'][:,:,2].min(1)],1))
    detail={k:indicators(v)for k,v in out.items()}
    detail['changing']=dict(flips=int(e['flip'].sum()),delta=stats2(e['drift']),time_ms=stats2(e['duration']))
    return out,detail,e
def stats2(x):return rnd(np.percentile(x,[5,50,95,100]),5)
def aggregate_near(trials):
    g=[r['near']for r in trials[:5]]
    return {k:np.sum([v[k]for v in g],axis=0).tolist()for k in ['pre_forward','pre_up5','positive','negative']}
def show_metrics(d):
    n=d['name']
    def count(b):return [b[k]for k in ['down','up','side','out','straight','push']]
    a=d['dynamic'];x=d['fixed']
    risk=d['trials'][3]['metrics']['before']['raw']['peak']
    print(n,d['step'],d['approach'],count(a['hold']['measured']),count(a['m7']['measured']),
          'empty',count(x['empty']['raw']),count(a['empty']['command']),count(a['empty']['measured']),
          'pre8',risk,flush=True)
def reference_check(d):
    for key,old in [('hold','hold'),('m7','reference'),('empty','empty')]:
        for typ in ['command','measured']:
            m=d['dynamic'][key][typ]
            v=val('aligned_updated')[old][typ]
            assert [m[k]for k in ['n','down','side','up','out','straight']]==v[:6]
            assert np.max(abs(np.array(v[6])-m['mean']))<.0001
    assert d['approach']['pre_forward']==576
@torch.inference_mode()
def evaluate(names,keep=False):
    begin()
    ctl=Predict()
    w,stat=kernel(samples('train'))
    meta=val('aligned_series_private')['profiles']
    histories=[Record(i,r['windows'])for i,r in enumerate(meta)]
    readings=[Recorded(i)for i in range(6)]
    ref=ref_offsets(readings[5])
    for name in names:
        ck=weights(name)
        ctl.set(ck)
        groups=[];dyn=[];trials=[];caches=[];arrays={}
        for i,(rec,r) in enumerate(zip(readings,histories)):
            a=observe(r,ctl)
            if name=='aligned':
                assert torch.equal(a['p'],r.use(name)['p']) and torch.equal(a['component'],r.use(name)['component'])
            if keep or name=='aligned':
                store_pt(f'{name}_{i}_private',a)
                caches.append(sha(DEST/f'{name}_{i}_private.pt'))
            t,subs,view=compare_raw(rec,i,a,ref)
            for k,v in view.items():arrays[f'r{i}_{k}']=v
            t['dynamic']={};part={}
            for label in ('gripped','slip'):
                if label not in r.windows:continue
                part[label],t['dynamic'][label],e=dynamic(r,ctl,a,w,label)
                for k in ['start','duration','path','sent']:arrays[f'r{i}_{label}_{k}']=e[k]
                if label=='slip':
                    t['onset']=direct(e)
            groups.append(subs);dyn.append(part);trials.append(t)
        z={}
        for k,series in [('fixed',groups),('dynamic',dyn)]:
            z[k]={tag:consolidate([series[j][part] for j,part in loc]) for tag,loc in
                [('hold',[(i,'gripped')for i in range(5)]),('empty',[(3,'slip')]),('m7',[(5,'gripped')])]}
        z['fixed']['before']=consolidate([groups[i]['before']for i in [0,3,5]])
        z['fixed']['closing']=consolidate([groups[i]['closing']for i in range(5)])
        np.savez_compressed(DEST/(name+'_private.npz'),**arrays)
        assert verify()
        d=dict(name=name,step=ck['step'],mode=ck['mode'],trials=trials,approach=aggregate_near(trials),
           caches=caches,total=sum(t['n']for t in trials),kernel=stat,station_ok=True,base=BASE_SHA,
           source=sha(Path(__file__)),at=clock(),**z)
        if name=='aligned':reference_check(d)
        write(name+'_field',d)
        show_metrics(d)
    print('PASS FIELD',flush=True)
if __name__=='__main__':evaluate([n for n in sys.argv[1:]if not n.startswith('--')],'--cache'in sys.argv)
