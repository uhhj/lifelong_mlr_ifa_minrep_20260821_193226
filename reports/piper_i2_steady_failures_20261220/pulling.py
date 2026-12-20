"""Compare pulling at equal depth and separate the loaded and released segments."""
from common_steady import *
from geometry import get_train,pct
def contributions(q1,q2):
    # Symmetric add-one-joint attribution integrated along the straight line in joint space.
    d=(q2-q1)
    mid=q1[:,None,:]+(np.arange(16)[None,:,None]+.5)*d[:,None,:]/16
    h=np.eye(6)*1.e-5
    jac=(fk(mid[:,:,None]+h)[0]-fk(mid[:,:,None]-h)[0]).mean(1)/2.e-5
    a=jac[:,:,2]*d
    z=fk(q2)[0][:,2]-fk(q1)[0][:,2]
    assert np.max(abs(a.sum(1)-z))<.02
    return a
def mid(q,x,start,stop):
    a=next((j for j in range(start,stop)if x[j,1]<170),stop)
    b=next((j for j in range(a,stop)if x[j,1]<100),stop)
    if b==stop or a>=b:return None
    v=contributions(q[a:b,:6],q[a+1:b+1,:6])
    return dict(first=int(a),stop=int(b),travel=rnd(x[b]-x[a],3),
          qdelta_deg=rnd(np.degrees(q[b,:6]-q[a,:6]),3),z_parts=rnd(v.sum(0),3))
def main():
    q,X,start,edges,tt=get_train()
    t=[mid(q,X,c,o+1)for c,o,*_ in edges]
    t=[v for v in t if v is not None]
    travel=np.array([a['travel']for a in t])
    demos=dict(n=len(t),range_xyz=pct(travel),range_q=pct([a['qdelta_deg']for a in t]),z_parts=pct([a['z_parts']for a in t]),
       below_minus25=int((travel[:,2]<-25).sum()))
    out=[]
    for i in [0,1,2,3,4,7]:
        b=Trial(i);k=load_at(b);e=opened(b,k);j=min(b.n-1,e)
        active=mid(b.q,b.x,k,e)
        if active:
            a,h=active['first'],active['stop']
            v=contributions(b.q[a:h,:6],b.p[a:h,:6])
            active.update(raw_z_parts=rnd(v.mean(0),3),intended_lower=int((v.sum(1)<0).sum()),n=h-a,
               sent_lower=int(((b.sent-b.mx)[a:h,2]<0).sum()),
               max_gap=rnd(np.abs(b.pred[a:h,2]-b.sent[a:h,2]).max()),
               cmd_move=rnd(b.sent[h]-b.sent[a]),abs_motor=rnd(np.median(abs(b.amps[a:h]))))
        # A fixed comparison close to the end of the run, without using out-of-range feedback.
        l=next((h for h in range(k,j)if b.q[h,6]<6),None)
        after=None
        if e<b.n:
            r=b.a[e]['pika_17_dispatch']
            wr=r['usb_written_ns']
            end=next((h for h in range(e+1,b.n)if b.u[h,6]!=55),b.n)
            v=next((h for h in range(e,end)if b.q[h,6]>=20.),None)
            w=next((h for h in range(e,end)if b.q[h,6]>=50.),None)
            def lag(d):
                return rnd((b.a[d]['feedback_ns']['gripper_ns']-wr)*1e-9,4)if d is not None else None
            f=b.at(b.t[e]+min(1.8,b.t[-1]-b.t[e]))
            after=dict(j=int(e),to20=lag(v),to50=lag(w),last=rnd(b.q[end-1,6]),wmax=rnd(b.q[e:end,6].max()),open_age=rnd(b.t[end-1]-b.tm[e],3),pos_at_send=rnd(b.mx[e]),xyz_after=rnd(b.x[f]-b.x[e]),angle_after=rnd(ang(b.r[f],b.r[e])),
                intent_time_from_load=rnd(b.tm[e]-b.t[k],3),after_amps=int(b.amps[f]),first20=v,first50=w,
                late_projection=rnd(np.mean(b.pred[e:f]-b.x[e:f],0)),travel_to20=rnd(b.x[v]-b.x[e]) if v else None)
        cmd=[(x['pika_17_dispatch']['sent_mm'],x['pika_17_dispatch']['usb_written_ns'])for x in b.a[:k+1]if x.get('pika_write_sent')]
        last=cmd[-1][1]
        out.append(dict(id=i,first_contact=int(k),loss=l,travel_until_loss=None if l is None else rnd(b.x[l]-b.x[k]),current_pct=pct(abs(b.amps[k:j])),
            close_start_ms=rnd((last-b.usb_ns)/1e6),closing_ms=rnd((b.a[k]['feedback_ns']['gripper_ns']-last)*1e-6),
            m=active,after=after,held_end=rnd(b.x[j]-b.x[k]),first_grip_before_last_close=len(cmd)>2))
    return dict(train=demos,records=out)
if __name__=='__main__':show(main())
