"""Separate new requests, inherited command lag and estimated response.
The neutral reference is a mathematical comparison. It is never a policy.
"""
from multi_step import *
from motion_history import rest
def counts(v):
    x,y,z=v.T
    return dict(n=len(v),mean=rnd(v.mean(0)),absolute=rnd(abs(v).mean(0)),
             pull=int(sum(y<-2)),push=int(sum(y>2)),up=int(sum(z>2)),down=int(sum(z<-2)),
             side=int(sum(abs(x)>2)),norm=rnd(norm(v).mean()),peak=rnd(norm(v).max()),
             chain=longest(y<-2),pull_avg=rnd(np.maximum(-y,0.).mean()),push_avg=rnd(np.maximum(y,0.).mean()))
def episode(x,w,sect):
    ix=x.windows(6,sect)
    assert len(ix)
    out={}
    for k in ['anchored','paired']:
        d=forecast(x,w[0],w[1],6,k,sect)
        sel=d['ok']
        out[k]=dict(n=len(ix),usable=int(sel.sum()))
        for v in ['measured','command']:
            z=d[v][sel]
            out[k][v]=counts(z)
            out[k][v]['first']=rnd(z[0])
        out[k]['after_six']=counts(d['measured'][sel&(ix>=ix[0]+6)])
    return out
def measures(rec,ar,sect):
    a,b=sect
    loc=slice(a,b)
    q=np.array([r['q']for r in rec.sent])
    m=np.array([r['measured_at_send']for r in rec.sent])
    direct,last=projected(rec,ar)
    seq,err=carried(rec,ar)
    assert len(seq)>=b
    reset=rest(rec,ar,np.arange(a,b))
    p=numpy(ar['p'])
    table=dict(raw=delta(q[loc],p[loc],0),synchronous=delta(q[loc],reset,0),
      matched=delta(m[loc],direct[loc],0), carried=delta(m[loc],seq[loc],0),
      held_over=delta(m[loc],last[loc],0), actual_lag=delta(q[loc],m[loc],0),
      target_step=delta(last[loc],direct[loc],0),iteration=delta(seq[a-1:b-1],seq[loc],0))
    res={k:counts(v)for k,v in table.items()}
    res.update(early={k:counts(v[:6])for k,v in table.items()},late={k:counts(v[6:])for k,v in table.items()})
    for k in ['raw','matched','carried']:
        v=table[k]
        res[k].update(first=rnd(v[0]),last=rnd(v[-1]),last_out=next((j for j in reversed(range(len(v)))if v[j,1]<-2),None))
    return res
def run(names):
    prep(False)
    i=3
    rec=Recorded(i)
    windows=priv('centered_comparison_private')['profiles'][i]['windows']
    start,stop=sect=windows['slip']
    assert stop-start==50
    x=Trace(rec.sent,windows['gripped'])
    base=previous_cache('centered',i)
    # Zero relative increment at every frame. Maintain measured phase,
    # gripper and unmodified virtual command history for lag diagnosis.
    z=dict(base,p=base['p'].clone())
    z['p'][:,:6]=torch.tensor(x.q)
    w,_=kernel(samples('train'))
    result={}
    for k,ar in [('rail',base),('zero_reference',z)]+[(k,cached(k,i))for k in names]:
        val0=measures(rec,ar,sect)
        val0['forecast']=episode(x,(ar,w),sect)
        print(k,[val0[m]['mean']for m in ['raw','matched','carried']],
          [val0['forecast']['paired'][j]['pull']for j in ['measured','command']],flush=True)
        result[k]=val0
    times=np.array([r['mono_ns']for r in rec.sent])[start:stop+1]
    assert clean()
    for name in names:
        save(name+'_lag',dict(role='diagnostic',seconds=rnd((times[-1]-times[0])*1.e-9,4),
             period=rnd(np.median(np.diff(times))*1.e-6),windows=sect,
             results={k:result[k]for k in ['rail','zero_reference',name]}))
    print('PASS',flush=True)
if __name__=='__main__':run(sys.argv[1:])
