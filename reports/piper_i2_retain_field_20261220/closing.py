"""Event comparisons with alternative width and prediction thresholds. No control code."""
from pathlib import Path
import sys,json
import numpy as np
from analyze28 import T,load,rnd,pct

levels=(25,20,16,14)
def trial(t,i):
    if not len(t.k): return {'trial':i+1,'first_close':None}
    j=int(t.j)
    index=np.arange(len(t.x))
    mask=(index>=j)&(index<=(209 if i==11 else index[-1]))
    t0=t.usb_ms[j]
    projections=t.b[:,1]-t.x[:,1]
    def onset(dy):
        ix=np.flatnonzero(mask&(projections< -dy))
        if not len(ix):return None
        k=int(ix[0])
        nxt=mask&(t.ms>=t.ms[k])&(t.ms<=t.ms[k]+100)
        return dict(window=k,cam_ms=rnd(t.cam[k]-t0,2),send_ms=rnd(t.ms[k]-t0,2),at_image=rnd(t.q[k,6],2),
            at_send=rnd(t.m[k,6],2),peak_out_next100=rnd(-projections[nxt].min(),3),
            target_range_next100=rnd(np.ptp(t.c[nxt,1]),3),count=int(nxt.sum()))
    def first(level):
        k=np.flatnonzero(mask&(t.q[:,6]<level))
        return int(k[0]) if len(k) else None
    def near(k):
        if k is None:return None
        return rnd(t.x[k,1],3)
    z=first(16)
    out=dict(trial=i+1,first_close=j,matched_y=[near(first(u)) for u in levels],
        predicted_pull={str(k):onset(k)for k in (1,2,3,4)},lowest_current_ma=int(t.current[mask].min()),
        first_close_to_under16_y=rnd(t.x[z,1]-t.x[j,1],3),send_measure_y16=rnd(t.y[z,1],3),
        until_under16_mean_raw_y=rnd(projections[j:z].mean(),3),
        first_to16_peak_y=rnd(t.x[j:z+1,1].max(),3),
        correction_after6=None)
    if i<4:
        f=first(6)
        tail=mask&(index>=f)
        idx=np.flatnonzero(tail)
        out['correction_after6']=dict(n=len(idx),not_closed=int((t.u[tail,6]!=5).sum()),
          max_raw_out=rnd(-min(projections[tail]),3),max_abs_out_last1s=rnd(max(abs(projections[t.ms>t.ms[-1]-1000])),3),
          last_width=rnd(t.q[-1,6],3),send_width16=rnd(t.m[z,6],3))
    return out
def verify(source,reference,dest):
    runs=[T(r)for r in load(source)]
    out=[trial(t,i)for i,t in enumerate(runs)]
    stats={}
    for level in levels:
        a=[r[str(level)]for r in load(reference)['train']if str(level)in r]
        stats[str(level)]=dict(n=len(a),y=pct([x['xyz'][1] for x in a]),delay_s=pct([x['delay']for x in a]),gap=sum(x['gap']for x in a))
    a=runs[2];b=runs[11]
    details=[]
    for t,k,v in ((a,140,143),(b,143,146)):
        s=slice(k,v+1)
        m0=t.ms[k]
        fit_y=np.interp(m0+100,t.ms,t.c[:,1])
        fit_obs=np.interp(m0+100,t.ms,t.y[:,1])
        details.append(dict(start=k,end=v,approx_target_delta_y_100ms=rnd(fit_y-t.c[k,1],3),
            approx_observed_delta_y_100ms=rnd(fit_obs-t.y[k,1],3),span_ms=rnd(t.ms[v]-t.ms[k],2),
            pending_y=rnd(t.b[s,1]-t.x[s,1],3),last_width_mm=rnd(t.m[v,6],3),
            target_step_y=rnd(t.c[v,1]-t.c[k,1],3),observed_step_y=rnd(t.y[v,1]-t.y[k,1],3)))
    res=dict(levels=list(levels),attempts=out,train=stats,first_four=[*details])
    p=Path(dest)
    if p.exists():assert load(p)==res
    else:p.write_text(json.dumps(res,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print('PASS',len(out),'episodes',len(stats),'thresholds')
if __name__=='__main__':verify(*sys.argv[1:])
