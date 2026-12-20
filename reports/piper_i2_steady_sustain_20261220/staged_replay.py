"""Offline staged I2 evaluation. The only handover is the predicted first drawer close.
Arm handover chooses a frozen expert. No scratch model, gating of CLOSE, timers or additional limits.
"""
from common_stage import *
from jaw_replay import Replay,go,arr
from contact_head import load_contact
from archive_features import project
from bus import TargetGuardFault
BASE=O/'i2_steady_pull_20261220'
PRIOR=O/'i2_contact_rail_20261220'
WIDTH=np.array([5.,30.,55.])
ARMS=['steady','sustain','hybrid','refined']
def selected():
    pick=read(D/'selected.json')['pick']
    p=D/(pick['tag']+'_best.pt')
    assert pick['sha']==sha(p)
    return load_contact(p)
def archive(i):
    ref=read(D/'archive_private.json')[i]
    p=D/('archive_%d.pt'%i)
    assert sha(p)==ref['cache']
    assert [ref[k]for k in ('window','log','inputs','n')]==read(D/'lock.json')['records'][i]
    a=load(p)
    if i>=2:
        h=read(BAL/'sustain_field.json')['caches'][i-2]
        for k,path,sha1 in [('sustain',BAL/f'sustain_{i-2}_private.pt',h),
                ('steady',BASE/f'private_baseline_{i-2}.pt',read(BASE/'selected_reproduction.json')['replay']['baseline'][i-2]['hash'])]:
            assert sha(path)==sha1
            prev=load(path)
            assert np.allclose(prev['p'][:,:6],a[k],atol=1.e-10,rtol=0.) and torch.equal(prev['p'][:,6],a['a23'])
    return a
def slices(i):
    p=PRIOR/'aligned_series_private.json'
    assert sha(p)=='b3a6fcc82c19d938cc770b483f11c28051d175975075da9b785c832bd6867a89'
    if i==0:return dict(approach=[0,106],near=[90,106],closing=[106,131],miss=[131,201])
    if i==1:return dict(approach=[0,128],near=[106,128])
    a=read(p)['profiles'][i-2]['windows']
    return {k:v for k,v in a.items()if k in ('approach','near','closing','gripped','slip','opening20')}
def stat(v):
    assert len(v)>0 and np.isfinite(v).all()
    x,y,z=v.T
    return dict(n=len(v),mean=v.mean(0).round(6),abs=np.abs(v).mean(0).round(6),
        p90=np.percentile(np.abs(v),90,axis=0).round(6),max=np.abs(v).max(0).round(6),
        min_z=float(z.min()),max_z=float(z.max()),side=int((abs(x)>2).sum()),down=int((z< -2).sum()),
        up=int((z>2).sum()),out=int((y< -2).sum()),push=int((y>2).sum()),forward=int((y>0).sum()),
        straight=int(((y< -2)&(abs(x)<2)&(abs(z)<2)).sum()))
def changes(a):
    return [[int(i),int(a[i])] for i in np.flatnonzero(np.r_[True,np.diff(a)!=0])]
def handover(goal):
    return np.maximum.accumulate(goal==5)
def select_targets(name,b,w):
    st,su=arr(b['steady']),arr(b['sustain'])
    if name=='steady':return st
    if name=='sustain':return su
    return np.where(handover(w)[:,None],su,st)
def scores(b,ar,w):
    u=[]
    for j in range(len(w)):
        v=project(ar[j].tolist()+[float(w[j])],b['meas'][j].tolist(),b['previous'][j].tolist(),
                  float(b['dt'][j]),b['q'][j].tolist())
        u.append(v[:6])
    return np.array(u)
def mark(b,w):
    trans=changes(w);idx=np.flatnonzero(w==5)
    ref=pos(arr(b['q'][:,:6]))
    t=(arr(b['send_ns'])-int(b['send_ns'][0]))/1.e9+float(b['dt'][0])
    return dict(changes=trans,sec=[round(float(t[i]),4)for i,g in trans],
        first_close=int(idx[0])if len(idx)else None,
        at=ref[idx[0]].round(4)if len(idx)else None,terminal=int(w[-1]))
@torch.no_grad()
def pathway(r,m,b,original=False):
    x,f,t=b['x'].cuda(),b['stage'].cuda(),b['t'].cuda()
    delta=torch.zeros_like(t) if original else torch.cat([m.step(a,c)for a,c in zip(x.split(256),f.split(256))])
    s,phase,logits=r.walk(x[None],f[None],t[None],delta[None])
    cmd=WIDTH[arr(s[0,1:,0]).astype(int)]
    if original:
        assert np.array_equal(cmd,arr(b['a23'])) and torch.equal(s[0,1:].cpu(),b['prior_output'])
        assert torch.equal(phase[0].cpu(),b['cls']) and torch.equal(logits[0].cpu(),b['logit'])
    margin=logits[0,:,0]-logits[0,:,1:].amax(1)
    return dict(w=cmd,before=arr(s[0,:-1]),stage=arr(phase[0]),delta=arr(delta),margin=arr(margin+delta))
def run(prefix='',factory=selected,engine=Replay,readout=pathway,selection='selected.json'):
    seed();meta=audit()
    m=factory()
    r=engine()
    rec=[];raw={}
    for i,src in enumerate(read(D/'archive_private.json')):
        b=archive(i);spans=slices(i)
        base=readout(r,m,b,True);trial=readout(r,m,b)
        ref=pos(arr(b['q'][:,:6]))
        row=dict(i=i,window=src['window'],n=len(ref),spans=spans,actual=mark(b,arr(b['recorded'][:,6])),
                 old=mark(b,base['w']),new=mark(b,trial['w']),models={})
        for tag,g in [('old',base),('new',trial)]:
            for key,v in g.items():raw[f'{i}_{tag}_{key}']=torch.from_numpy(v.copy())
        for name in ARMS:
            w=(trial if name=='refined'else base)['w']
            pred=select_targets(name,b,w)
            projected=scores(b,pred,w)
            if (i<2 and name=='sustain') or (2<=i<7 and name=='steady'):
                assert np.allclose(projected,b['recorded'][:,:6],atol=1.e-9,rtol=0)
            if name in ['hybrid','refined']:
                route=handover(w)
                assert np.array_equal(pred[~route],arr(b['steady'])[~route])
                assert np.array_equal(pred[route],arr(b['sustain'])[route])
            u=pos(pred)-ref
            z=pos(projected)-pos(arr(b['meas'][:,:6]))
            s={}
            for key,(a,h) in spans.items():
                s[key]=dict(raw=stat(u[a:h]),projected=stat(z[a:h]),closed=int(np.sum(w[a:h]==5)),
                      opened=int(np.sum(w[a:h]==55)),paired=int(np.sum((w[a:h]==5)&(u[a:h,1]<-2))))
            row['models'][name]=s
            raw[f'{i}_{name}_raw']=torch.from_numpy(u)
            raw[f'{i}_{name}_projected']=torch.from_numpy(z)
        if i==0:
            row['edge']=[[k,float(base['margin'][k]),float(trial['margin'][k]),float(trial['delta'][k])]for k in (106,108,110,131,200)]
        print(src['window'],row['old']['changes'],row['new']['changes'],row['new']['at'],flush=True)
        rec.append(row)
    n=sum(r['n']for r in rec)
    assert n==2161
    info=dict(replay=rec,n=n,parent=meta,selected=read(D/selection)['pick'],raw=pack(prefix+'fixed_private.pt',raw))
    save(prefix+'fixed.json',info)
    assert audit()==meta
    print('PASS',n)
if __name__=='__main__':run()
