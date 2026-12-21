"""Recompute the existing motion projection without touching the controller or any interface."""
from front41 import *
from i1_native_can import bounded_i1_target
from bus import TargetGuardFault
def trace(i):
    r=[json.loads(b)for b in priv(i).open('rb')if b.strip()]
    start=next(j for j in r if j['event']=='start')
    finish=next(j for j in r if j['event'] in ('target_guard_fault','end'))['mono_ns']
    rows=[j for j in r if j.get('sent')]
    def h(k):return np.asarray([b[k]for b in rows])
    rel=lambda x:(x-start['mono_ns'])*1.e-9
    return dict(meas=h('measured_at_send'),initial=np.array(start['initial']),t=rel(h('mono_ns')),q=h('q'),
         ts=rel(h('send_started_ns')),tc=rel(h('stamp')),sent=h('sent'),raw=h('p'),end=rel(finish),
         actual=next(j['mono_ns'] for j in r if j['event']=='end')*1.e-9-start['mono_ns']*1.e-9)
def dispatch(b,proposal,accumulated):
    out=[];last=b['initial'].tolist()
    for j,(p,a,t)in enumerate(zip(proposal,b['meas'],b['t'])):
        if not accumulated and j:last=b['sent'][j-1].tolist()
        dt=t-(b['t'][j-1]if j else 0.)
        try:z=bounded_i1_target(p.tolist(),a.tolist(),last,dt,b3_tracking=True,arm_only=True)
        except TargetGuardFault as e:
            return np.asarray(out),dict(ok=False,n=j,first=float(t),reason=str(e)[:150])
        last=z+[float(p[6])]
        out.append(last)
    return np.asarray(out),dict(ok=True,n=len(out))
def endpoints(i,p):
    b=trace(i)
    orig,r=dispatch(b,b['raw'],True)
    assert r['ok'] and np.max(abs(orig-b['sent']))<1.e-6,(i,np.max(abs(orig-b['sent'])))
    native,z=dispatch(b,p,True)
    single,v=dispatch(b,p,False)
    assert v['ok']
    band=(b['t']>b['end']-1.)&(b['t']<b['end'])
    def evidence(p,o):
        dz=(pose(p)-pose(b['q']))[band,2]
        nz=(pose(o)-pose(b['meas']))[band,2]
        lead=np.rad2deg((p[:,4]-b['q'][:,4])[band])
        j5=np.rad2deg((o[:,4]-b['meas'][:,4])[band])
        return dict(n=len(dz),down=int(np.sum(dz<0.)),med=np.median(dz),single_down=int(np.sum(nz<0.)),single_med=np.median(nz),
          j5=np.median(lead),single_j5=np.median(j5),j5_peak=np.max(np.abs(j5)))
    return b,native,single,dict(before=evidence(b['raw'],orig),after=evidence(p,single),sequential=z,native_check=np.max(abs(orig-b['sent'])))
if __name__=='__main__':
    for i in range(1,13):
        b=trace(i)
        _,_,_,z=endpoints(i,b['raw'])
        print(i,z['before']['n'],z['before']['down'],round(z['before']['med'],2),z['native_check'])
