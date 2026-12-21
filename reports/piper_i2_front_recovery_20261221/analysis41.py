"""Paired endpoint summaries. All motion metrics are action projections on the logged states."""
from project41 import *
from proposal41 import *
from seal41 import manifest
from i2_m6_motion import split_goal
def first_index(m):
    v=np.flatnonzero(m)
    return int(v[0])if len(v)else None
def rising(m):
    return np.flatnonzero(m&~np.r_[False,m[:-1]])
def events(y,t):
    k=np.flatnonzero(np.r_[True,y[1:]!=y[:-1]])
    return [[int(j),int(y[j]),float(t[j])]for j in k]
def power(t,u):
    g=np.arange(t[0],t[-1],.005)
    x=np.stack([np.interp(g,t,z)for z in np.rad2deg(u[:,:6]).T],1)
    x-=np.c_[g,np.ones(len(g))]@np.polyfit(g,x,1)
    h=np.hanning(len(x));z=np.fft.rfft(x*h[:,None],axis=0)
    f=np.fft.rfftfreq(len(x),.005)
    value=(2.*abs(z[(f>=4)&(f<=10)])**2).sum(0)/(len(x)*(h@h))
    return float(np.sqrt(value.mean()))
def roughness(t,u):
    r=np.rad2deg(u[:,:6]);d=np.diff(r,axis=0)
    return [power(t,u),float(np.sqrt((np.diff(d,axis=0)**2).mean())),abs(d).max()]
def projected(u,q,idx):
    d=pose(u[idx])-pose(q[idx])
    return [int((d[:,2]<0).sum()),float(np.median(d[:,2])),float(np.rad2deg(u[idx,4]-q[idx,4]).mean())]
def contact(i,z,b,p,n,s,notes):
    front=z['mix']>0
    active=np.flatnonzero(front);start=first_index(front)
    j=np.where((b['t']>b['end']-1)&(b['t']<b['end']))[0]
    h=np.array(notes['hot'],dtype=int)
    def compare(ix):
        return dict(n=len(ix),raw=projected(b['raw'],b['q'],ix),new=projected(p,b['q'],ix),
                    original=projected(b['sent'],b['meas'],ix),native=projected(n,b['meas'],ix),step=projected(s,b['meas'],ix))
    last=compare(j)
    assert (last['raw'][0],last['original'][0],last['n'])==(notes['down'],notes['sent'],notes['last'])
    high=compare(h)if len(h)else None
    if high is not None:high.update(lead=b['t'][h[0]]-b['t'][start],max_lag_ms=notes['max_lag_ms'])
    return dict(last=last,high=high,active=len(active),start=start,seconds=None if start is None else b['ts'][start],entries=len(rising(front)))
def quality(i,b,z,p,n,dev):
    m=data('tracks%d'%i)
    ref=data('tracking')['ref'][12:15];A=data('projection')['A']
    shift=m['xyz']-ref
    raw=z['pt'][:,:3]-ref
    prev=b['sent']
    e=first_index(b['raw'][:,6]==5)
    last=b['end'];time=b['t']
    v=pose(b['meas'])
    # Report the independent single-view proxy too. No confidence threshold in prediction.
    def score(u,obs):
        inc=(pose(u)-v)@A
        return np.linalg.norm(obs,axis=1)-np.linalg.norm(obs+inc,axis=1)
    y=[score(k,shift)for k in (prev,dev,n)]+[score(k,raw)for k in (prev,n)]
    def group(ix):
        return dict(n=len(ix),better=[int((t[ix]>0).sum())for t in y],gain=[np.median(t[ix])for t in y],ncc=np.median(z['pt'][ix,4]))
    ids=rising(b['raw'][:,6]==5)
    one=group(np.flatnonzero((time>time[e]-1)&(time<=time[e]))) if e is not None else None
    frame=np.flatnonzero(z['mix']>0)
    return dict(jump=[np.abs(np.diff(u,axis=0)).max()for u in [raw,shift]],pre=one,
        end=group(np.flatnonzero((time>last-1)&(time<last))),active=group(frame),opportunities=group(ids)if len(ids)else None,
        commands=[roughness(time,k)for k in (prev,dev,n)])
def preserved(i,b,a,z,p,n,ref):
    y=b['raw'];t=b['ts'];m0=a['mode'];m=z['mode']
    o=first_index(m0=='release');k=first_index(m=='release')
    c=first_index(y[:,6]==5)
    assert first_index(p[:,6]==5)==c
    e=first_index(a['used']);assert e==first_index(z['used'])
    assert np.all(p[c:k,6]==5)and np.all(p[k:e,6]==55)
    assert np.array_equal(p[:k],y[:k])
    pick=first_index(y[:,6]==30)
    free=ref['free'];op=ref['open'];jx=np.arange(len(p))
    assert op==np.flatnonzero(y[:,6]==30)[-1]+1
    assert p[op,6]==55 and first_index(p[:,6]==30)==pick
    assert np.all(p[pick:op,6]==30.)and np.all(p[op:free+1,6]==55.)
    # The original observation artifact affected the parent at frame 625.
    altered=625 if i==1 else len(p)
    assert np.array_equal(y[e:altered],p[e:altered])
    clean=data('repaired1')['pred'] if i==1 else y
    assert np.array_equal(p[e:],clean[e:])
    dz=pose(p)[:,2]-pose(b['q'])[:,2]
    up=first_index((b['t']>=t[op])&(dz>2.))
    assert up is not None and b['t'][up]>=b['tc'][free]
    phase5=first_index((jx>=op)&(p[:,6]==5))
    native=np.max(abs(n[e:altered]-b['sent'][e:altered]))
    assert native<1.e-6
    lead=pose(p[k:o+1])-pose(b['q'][k:o+1])
    return dict(handle=c,request=[o,k],seconds=[t[o],t[k]],lead=t[o]-t[k],span_mm=[z['span'][o],z['span'][k]],
        exposure=[z['pt'][o,6],z['pt'][k,6]],extra_motion=float(abs(lead[:-1,:3]).max())if o>k else 0.,
        transfer=e,at=t[e],first_at_cube=pick,open=op,clear=free,withdraw=[ref['up'],up],clear_to_request_ms=(b['t'][up]-b['tc'][free])*1.e3,
        prep=phase5,remaining=30.-t[phase5],equal_observed=altered-e,equal_clean=len(p)-e,unchanged_send=native)
def work(i,key='final'):
    note=get('notes')[str(i)]
    a=data('base%d'%i);z=data(key+str(i));p=z['pred']
    b,n,s,guard=endpoints(i,p)
    pg=data('candidate%d'%i)['pred']
    dev,stat=dispatch(b,pg,True)
    assert stat['ok']and guard['sequential']['ok']
    assert np.array_equal(z['mm'],p[:,6]) and np.array_equal(p[:,6],pg[:,6])
    assert len(b['t'])==note['n'] and np.array_equal(a['pred'],b['raw'])
    assert get('base%d'%i)['max_diff']==0
    prefix=dict(n=len(n),events_before=events(b['raw'][:,6],b['ts']),events_after=events(p[:,6],b['ts']),
       grip5=[len(rising(x[:,6]==5))for x in (b['raw'],p)],entry=[first_index(a['used']),first_index(z['used'])],
       end=b['end'],all_native_steps=len(n),native_peak_deg=np.rad2deg(abs(n[:,:6]-b['meas'][:,:6])).max(),
       motion=contact(i,z,b,p,n,s,note))
    if note['free']>=0:
        prefix['held']=preserved(i,b,a,z,p,n,note)
    else:
        assert not z['used'].any()and np.all(p[:,6]==55.)
        prefix['aim']=quality(i,b,z,p,n,dev)
    return prefix
if __name__=='__main__':
    mode=sys.argv[1];torch.set_num_threads(2)
    tasks=list(map(int,sys.argv[2:]))or list(range(1,13))
    items={}
    for i in tasks:
        f=work(i,mode)
        items[str(i)]=f
        emit(i,f['n'],f['motion']['active'],f['motion']['last']['native'][0],f['entry'])
    if len(tasks)==12:save(mode+'_audit',items)
    emit('COMPLETE')
