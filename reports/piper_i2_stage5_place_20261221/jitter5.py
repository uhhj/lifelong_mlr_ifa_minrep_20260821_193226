"""Command-domain comparison using the installed native actuator math and archived observations.
This is a causal replay of targets. Actual motion is not a result of replay."""
from observed5 import *
from reconcile5 import Smoother,filter_run,test,runs
from i1_native_can import bounded_i1_target
def dispatch(b,proposal):
    last=b['initial'].tolist()
    u=[]
    for i,(q,p,t) in enumerate(zip(b['meas'],proposal,b['t'])):
        try:target=bounded_i1_target(p.tolist(),q.tolist(),last,t-(b['t'][i-1]if i else 0.),b3_tracking=True,arm_only=True)
        except Exception as e:
            from bus import TargetGuardFault
            if isinstance(e,TargetGuardFault):e.step=i
            raise
        last=target+[float(p[6])]
        u.append(last)
    return np.array(u)
def energy(t,x,lo,hi):
    g=np.arange(lo,hi-.0005,.005)
    v=np.stack([np.interp(g,t,z)for z in x.T],axis=1)
    v-=np.c_[g,np.ones(len(g))]@np.polyfit(g,v,1)
    w=np.hanning(len(g))
    a=np.fft.rfft(w[:,None]*v,axis=0)
    p=2*abs(a)**2/(len(g)*(w@w));f=np.fft.rfftfreq(len(g),.005)
    return np.sqrt(p[(f>=4)&(f<=10)].sum(0))
def summarize(b,u):
    t=b['t'];n=len(t);q=u[:,:6];xyz=pose(q)
    close=next(j for j in range(n)if b['jointview'][j]and b['p'][j,6]==30)
    start=np.flatnonzero(b['jointview'])[0]
    stats={}
    for k,(lo,hi)in dict(transit=(t[start],t[close]),near=(t[close]-.60,t[close]+.40),lift=(t[close],t[close]+3.)).items():
        a=energy(t,np.c_[xyz[:,:3],np.rad2deg(q)],lo,hi)
        stats[k]=dict(X=a[0],xyz=np.linalg.norm(a[:3]),axis=np.linalg.norm(a[3:]),j5=a[7])
    h=xyz[close+1:np.searchsorted(t,t[close]+1.2),:3]
    return dict(bands=stats,close=close,position=xyz[close,:3],rise=h.max(0)[2]-xyz[close,2],
        shift=h[-1]-xyz[close,:3],start=start,at_peak=h[np.argmax(h[:,2])],max_step_deg=np.rad2deg(abs(np.diff(q,axis=0))).max())
def smooth(b,weights,p=None):
    if p is None:p=b['p']
    outv=p.copy()
    f=Smoother(weights)
    for i in np.flatnonzero(b['jointview']):
        outv[i,:6]=f.apply(b['q'][i],p[i])
    return outv
def compare(i,w):
    b=cached(i)
    base=dispatch(b,b['p'])
    if i<2:assert np.max(abs(base-b['sent']))<.00001
    old=summarize(b,base)
    res={'base':old,'current_pose':summarize(b,b['meas'])}
    for name,weight in w.items():
        p=smooth(b,weight)
        try:u=dispatch(b,p)
        except Exception as e:
            if not hasattr(e,'step'):raise
            emit('mismatch',i,name,e.step,tostring:=str(e))
            res[name]=dict(inconsistent=True,frame=e.step,message=tostring)
            continue
        s=summarize(b,u)
        assert np.array_equal(p[:,6],b['p'][:,6])
        assert np.array_equal(p[:s['start']],b['p'][:s['start']])
        d=np.linalg.norm(fk(u[:,:6])[0]-fk(base[:,:6])[0],axis=1)
        s['deviation_mm']=np.percentile(d[b['jointview']],[50,95,100])
        s['close_mm']=d[s['close']]
        s['arm_error']=np.max(np.rad2deg(abs(u[:,:6]-b['meas'][:,:6])))
        res[name]=s
    emit(i,[(m,np.round([h['bands'][g]['X']for g in ('transit','near','lift')],3).tolist(),np.round(h['rise'],1),np.round(h.get('close_mm',0),1))for m,h in res.items()if 'bands'in h])
    return res
def main():
    init();state()
    fw=get('broad')['best']['choice']
    spec=get('smooth')['selected']['weights']
    variants={'reconcile':spec,'broad':[fw,fw]}
    aa,bb=np.array(spec)
    variants.update(balanced=[aa,bb/bb.sum()],motion=[aa,bb*(1+bb.sum())/(2*bb.sum())])
    reps=[compare(i,variants)for i in range(3)]
    out('jitter',dict(variants=variants,records=reps))
if __name__=='__main__':main()
