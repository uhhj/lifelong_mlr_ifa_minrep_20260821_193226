"""Open-loop stress bank. Synthetic loss, delayed reopening and return to a demonstration.
Only recorded demonstrations from the requested split are used. Not a physics success estimate.
"""
from phase_run import *
from recode import Trunk
from numpy.lib.stride_tricks import sliding_window_view
@torch.inference_mode()
def create(sp,alt=False,diverse=False):
    if diverse:assert sp=='train' and not alt
    seed(77);audit();rng=np.random.default_rng(1239 if sp=='val'else 2423)
    b=frozen(sp);model=Trunk();cases=[]
    ids=arr(b['j']);orig=arr(b['x'][:,-7:]);x0=arr(b['x'][:,-56:]).reshape(-1,8,7)
    for ep,anchor in enumerate(read(D/('anchors_'+sp+'_private.json'))):
        if not anchor:continue
        c=np.searchsorted(ids,anchor['c'])
        for scenario in ['miss','slip']:
            start=np.searchsorted(ids,anchor['touch'])+(0 if scenario=='miss'else 5)
            if b['before'][start,0]!=0.:continue
            for wait in ([2,7,16] if alt else [1,4,10]):
                patterns=[(1.6,8),(3.6,18),(5.35,23)]if alt else [(2.,12),(5.,12)]
                for floor,L in patterns:
                    if diverse:
                        L=int(rng.integers(6,30));wait=int(rng.integers(1,22))
                        floor=float(rng.uniform(1.4,5.9))
                    ramp=np.linspace(floor,55.,L)
                    if diverse:
                        pace=np.exp(rng.normal(0,.23,L-1)).cumsum()
                        ramp=np.r_[floor,floor+(55.-floor)*pace/pace[-1]]
                    end=wait+len(ramp)+3
                    src=np.r_[np.full(wait+len(ramp),start),np.arange(c-3,c+15)]
                    n=len(src)
                    w=np.r_[np.full(wait,floor),ramp,np.full(3,55.),np.minimum(orig[c:c+15,6]*1.e3,55.)]
                    if alt or diverse:
                        w[:wait+L]+=rng.normal(0.,.17,wait+L)
                    if diverse:
                        w[wait+L:wait+L+3]+=rng.normal(0.,.12,3)
                    assert len(w)==n
                    obs=np.r_[x0[start,:7],orig[src]].copy()
                    obs[7:,6]=w*.001
                    history=sliding_window_view(obs,8,axis=0).transpose(0,2,1).copy()
                    cases.append(dict(ep=ep,scenario=scenario,wait=wait,floor=floor,start=int(start),n=n,end=end,
                        rows=src,history=history,w=w))
    seq=np.concatenate([k.pop('rows')for k in cases])
    history=np.concatenate([k.pop('history')for k in cases])
    observed=np.concatenate([k.pop('w')for k in cases])
    times=np.concatenate([float(b['t'][k['start']])+np.arange(k['n'])/30. for k in cases])
    epi=np.repeat(np.arange(len(cases)),[k['n']for k in cases])
    xx=[];ff=[]
    # Rebuild the seven previous observations, including visual context, with a single timestamp order.
    seen=np.vstack([np.r_[np.arange(it['start']-7,it['start']),seq[epi==i]][np.arange(it['n'])[:,None]+np.arange(8)]
                    for i,it in enumerate(cases)])
    for j in np.array_split(np.arange(len(seq)),math.ceil(len(seq)/48)):
        v=b['x'][seen[j],2054:3078].contiguous()
        x,f=model.rebuild(b['x'][seq[j]],b['f'][seq[j]],history[j],v)
        xx.append(x);ff.append(f)
    d=dict(ep=torch.from_numpy(epi),x=torch.cat(xx),f=torch.cat(ff),t=as_tensor(times))
    d['x'][:,3078:4102]=d['x'][:,2054:3078]-b['x'][seen[:,:3],2054:3078].mean(1)
    current=d['x']
    view=bands(arr(b['wrist'][seq]))
    geo=measure(arr(current),view)
    init=b['before'][[k['start']for k in cases]]
    flags=torch.zeros((len(cases),2));flags[:,0]=1
    name=('diverse_'if diverse else 'vary_'if alt else 'sequences_')+sp
    path=name+'.pt'
    h=pack(path,dict(d=d,cases=cases,geo=as_tensor(geo),init=init,flags=flags,width=as_tensor(observed)))
    save(name+'.json',dict(n=len(seq),episodes=len(cases),private=h))
    log('built',sp,len(seq),len(cases))
def bank(sp,alt=False,diverse=False):
    if sp=='test':assert (D/'selection.json').exists()
    p=D/(('diverse_' if diverse else 'vary_'if alt else 'sequences_')+sp+'.pt')
    assert sha(p)==read(p.with_suffix('.json'))['private']
    return load(p)
def report_seq(sp,model,name,alt=False):
    y=bank(sp,alt);d=y['d']
    z=chrono(model,d,y['geo'],(y['init'],y['flags']))
    a=arr(z['code'])
    rows=[]
    for i,k in enumerate(y['cases']):
        ii=arr(d['ep'])==i;w=arr(y['width'])[ii]
        m=a[ii];p=arr(z['prob'][ii])
        idx=np.flatnonzero(m==2)
        j0=int(idx[0])if len(idx)else len(m)
        stop=k['end']-4;back=k['end']
        early=np.flatnonzero((np.arange(len(m))>j0)&(np.arange(len(m))<stop)&(m!=2))
        close=np.flatnonzero((np.arange(len(m))>=stop)&(m==0))
        row=dict(**k,first=j0,opened=j0<k['wait']+1,early=bool(len(early)),reclose=bool(len(close)),
            reindex=int(close[0])-back if len(close)else None,
            further_open=bool(len(close) and (m[close[0]+1:]==2).any()),
            switches=int(np.sum(np.diff(m)!=0)),p0=float(p[0,EMPTY]),
            stopped=bool((m[:k['wait']]==2).all()),mean_empty=float(p[:k['wait'],EMPTY].mean()))
        rows.append(row)
    def describe(g):
        return dict(n=len(g),**{k:sum(int(r[k]) for r in g)for k in ['opened','stopped','early','reclose']},
           further_open=sum(r['further_open']for r in g),
           complete=sum(int(r['opened'] and r['stopped'] and not r['early'] and r['reclose'])for r in g),
           wait_median=float(np.median([r['first'] for r in g])))
    summary={k:describe([r for r in rows if r['scenario']==k])for k in ['miss','slip']}
    save(name+'_'+sp+'.json',dict(summary=summary,detail=rows))
    log(sp,summary)
    return z
if __name__=='__main__':
    sp=sys.argv[1];seed();audit()
    if 'rebuild' in sys.argv or not (D/('sequences_'+sp+'.json')).exists():create(sp)
    report_seq(sp,Triplet().eval(),sys.argv[2])
    log('PASS')
