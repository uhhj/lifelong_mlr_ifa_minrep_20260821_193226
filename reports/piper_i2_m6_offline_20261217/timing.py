"""Offline jaw timeline. No device access or changes to joint or jaw packets."""
from replay import *
from pika_usb17 import POSITION
def radius(x):return np.linalg.norm((x-np.median(place,axis=0))/np.std(place,axis=0),axis=-1)
R90=float(np.quantile(radius(place),.90))
def schedule(t,x,q,c,p,h,look=0.):
    # Advance only a delivery opening. Never defer an original transition.
    # No future feedback. An early edge rejoins the old sequence at its open.
    start=None
    advance=False
    y=[]
    for i,goal in enumerate(p[:,6]):
        if goal==55:
            advance=False
            start=None
        elif start is None:start=i
        if start is not None:
            plan=h[i]['plan']
            near=max(start,i-4)
            vel=(x[i]-x[near])/max(.001,t[i]-t[near])
            w=np.median(q[near:i+1,6])
            hold=t[i]-t[start]
            rad=angle(w)
            delay=hold*(rad-ang[5])/max(.001,ang[55]-rad)
            transfer=plan['cube_phase'][5]*plan['delivery_score']
            if (transfer>.5 and np.median(c[near:i+1])<-900 and
                delay>23.-t[i]-2. and radius(x[i]+look*vel)<=R90):
                advance=True
        y.append(55 if advance else goal)
    return np.asarray(y)
def inspect(k):
    f=F[k-1]
    t,q,p,x,c,g,a,h=calc(f)
    st=get(f)[1]
    motor=rd(f.with_suffix('')/'pika_motor_history.json')
    m=np.array(motor['rows'],dtype=float)
    result={}
    for name,look in [('recorded',None),('current',0.),('lead',.2),('early',.35)]:
        goal=p[:,6] if look is None else schedule(t,x,q,c,p,h,look)
        tracker=OpenObserver()
        writes=[]
        for i,item in enumerate(a):
            grip=item['gripper_at_image']
            event=tracker.update(t[i]+st['mono_ns']*1e-9,goal[i],grip['stamp_ns'],grip['width_mm'],grip['current_ma'],grip['status'])
            if event:
                assert POSITION[int(goal[i])][0]==0x17
                writes.append(i)
        if look is None:assert writes==g.tolist(),(k,writes,g)
        edges=np.r_[0,np.flatnonzero(np.diff(goal))+1]
        rec=dict(changes=int(sum(goal!=p[:,6])),edges=edges.tolist(),writes=writes)
        if k in [2,4]:
            i,j=edges[-2:]
            r=angle(np.median(q[j-2:j+1,6]))
            ratio=(r-ang[5])/(ang[55]-r)
            delay=(t[j]-t[i])*ratio
            rec.update(open=brief(t[j]),duration=brief(t[j]-t[i]),w=brief(np.median(q[j-2:j+1,6])),xyz=field(x[j]),rad=brief(radius(x[j])),ratio=brief(ratio),
                onset=[brief(t[j]+delay*b) for b in [.8,1.,1.2]],lead=brief(t[np.flatnonzero(np.diff(p[:,6]))[-1]+1]-t[j]))
            if look is None:
                tx=[round((a[e]['pika_17_dispatch']['usb_written_ns']-st['mono_ns'])*1e-9,5) for e in writes[-2:]]
                stop=(motor['stop_ns']-st['mono_ns'])*1e-9
                valid=m[(m[:,1]>0)&(m[:,0]<=motor['stop_ns'])]
                hit=valid[valid[:,1]>rec['w']+.25]
                rec.update(usb=tx,stop=brief(stop),delay=brief(stop-tx[0]),first=brief((hit[0,0]-st['mono_ns'])*1e-9)if len(hit)else None,
                    last=brief(valid[-1,1]),samples=len(valid),bad=len(m)-len(valid),current=int(np.median(valid[:,4])),
                    status=np.unique(valid[:,5]).tolist(),voltage=field(np.unique(valid[:,6])),temperature=field(valid[:,8:10].max(0)))
        result[name]=rec
    return result
if __name__=='__main__':
    refs=rd(D/'load.json')
    handles=[r for r in refs['data'] if r[1]=='I2' and 12<r[5]<15 and r[6]<-900 and r[10]>1]
    cubes=[r for r in refs['data'] if r[1]=='I2' and 35<r[5]<40 and r[6]<-900 and r[10]>5]
    res=dict(history=[refs['runs'],len(refs['data'])],r90=brief(R90),examples=[[row[i] for i in (0,2,5,6,7,10,11,14,18)] for row in handles+cubes],
        handle_mae=brief(np.mean([abs(r[11]-r[14])for r in handles])),runs=[inspect(i) for i in range(1,5)])
    dump6('timing.json',res)
    print('done')
