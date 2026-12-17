"""Confirm predicted changes at the last observed grasp and replay the full send path."""
from score import pred
from inputs import *
from i1_native_can import bounded_i1_target
from bus import TargetGuardFault
def check(k):
    t,q,p,a,h,ix=field_obs(k-1)
    out={}
    for name in ['old','candidate']:
        rr=pred('r'+str(k),name)
        closed=rr['closed'].ravel()[:len(t)]
        y=np.vstack([solve(q[i,:6].astype('f'),r)[:n] for i,r,n in zip(ix,rr['rel'],rr['n'])])
        prev=a[0]['sent']
        errors=[]
        track=[]
        fault=None
        for i in range(1,len(t)):
            width=5 if closed[i] else 55
            dt=(a[i]['mono_ns']-a[i-1]['mono_ns'])*1e-9
            try:
                prev=bounded_i1_target(y[i].tolist()+[width],a[i]['measured_at_send'],prev,dt,
                                       b3_tracking=True,arm_only=True)+[width]
            except (TargetGuardFault,ValueError):
                fault=i
                break
            errors.append(float(max(abs(np.array(prev[:6])-a[i]['sent'][:6]))))
            track.append(prev[:6])
        item=dict(n=len(track),fault=fault,max_change_rad=max(errors))
        if name=='old':
            assert max(errors)<1e-6 and fault is None
        if k!=3:
            x,r=fk(q[ix,:6])
            pred_end=x[-1]+r[-1]@rr['rel'][-1,-1,:3]
            item.update(observed=field(x[-1]),forecast8=field(pred_end),
                last_observable_target=field(fk(y[-1])[0]),width=field(q[ix[-1],6]))
            if fault is None:
                points=fk(np.asarray(track)[np.arange(328,377,8)+6])[0]
                item['mean_pose']=field(points.mean(0))
                item['last_dispatch']=field(fk(np.array(track[-1]))[0])
        out[name]=item
    return out
if __name__=='__main__':
    data={str(k):check(k)for k in [2,4,3]}
    save('continuous.json',data)
