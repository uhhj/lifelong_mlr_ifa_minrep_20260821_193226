"""Continuous offline replay: no block-wise reset to historical commands."""
from correction import *
from motion import coordinated,OpenObserver
from bus import TargetGuardFault
from pika_usb17 import POSITION
import hashlib,struct

def stream(k,bank):
    d=dict(np.load(root/f'run{k}.npz'))
    q,p,t,starts,writes=(d[u] for u in ('q','p','t','starts','writes'))
    f=files[k-1]
    _,_,a,h=get(f)
    assert rd(root/'baseline.json')['runs'][k-1]['sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
    views=rgb(f,h[0])
    return d,q,p,t,starts,writes,views,a,h

def full(pack,bank,mode):
    d,q,p,t,starts,writes,views,a,h=pack
    ctl=Correction(bank,q[0],views)
    prev=d['prev']
    sent=[]; events=[]; step=[]; gaps=[]
    usb=OpenObserver()
    for j,(i,end) in enumerate(zip(starts,np.r_[starts[1:],len(t)])):
        pred=ctl.plan(q[i],p[i:end],d['wrist'][j],d['kind'][j],d['phase'][j],
                      retry=mode=='M5',view=mode in ('aligned','M5'))
        assert np.array_equal(pred[:,6],p[i:end,6])
        for row,l in zip(pred,range(i,end)):
            kind={'M4':'m4','common':'common'}.get(mode,'coord')
            m=d['measured'][l]
            blend=1. if mode=='coord' else ctl.urgency
            v=coordinated(row,m,prev,d['dt'][l],kind,blend)
            gaps.append(np.max(abs(np.rad2deg(m[:6]-prev[:6]))))
            step.append(np.max(abs(np.rad2deg(v-prev[:6])))/min(.05,d['dt'][l]))
            assert step[-1]<24+1.e-8
            ctl.acknowledge(row[6])
            ts=a[l]['send_started_ns']*1e-9
            result=usb.update(ts,row[6],int(d['stamp'][l]),q[l,6],int(d['current'][l]),int(d['status'][l]))
            if result:
                typ,goal=result
                if typ=='edge' or mode=='M5':
                    # Serialize into memory only. No device or broker is opened.
                    pkt=POSITION[goal]
                    opcode,position,tail=struct.unpack('<Bf2s',pkt)
                    assert opcode==0x17 and tail==b'\r\n' and np.isfinite(position)
                    events.append([l,round(float(t[l]),3),typ,int(goal),field(q[l,6]),int(d['current'][l]),hashlib.sha256(pkt).hexdigest()[:12]])
            prev=np.r_[v,row[6]]
            sent.append(v)
    assert [b[0] for b in events if b[2]=='edge']==writes.tolist()
    sent=np.asarray(sent)
    u,r=fk(sent)
    v,b=fk(d['sent'][:,:6])
    med=R.from_matrix(fk(bank['paths'][:,-1])[1]).mean().as_matrix()
    # Independent outcome reference, never passed to the planner.
    ref=fk(np.load(root/'run1.npz')['q'][130,:6])[1]
    out=[]
    for w,e in zip(writes[1::2],writes[2::2]):
        if w>350:continue  # annotated wood picks at 354 and 358, scoring only
        j=np.searchsorted(starts,w,'right')-1
        hit=rod(bank['base'],d['wrist'][j])
        duv=hit[:2]-bank['center']
        near=int(w+np.argmin(abs(q[w:e,6]-16)))
        info=[]
        for l in [w,min(w+7,e-1),near]:
            correction=np.r_[u[l]-v[l],100*R.from_matrix(b[l].T@r[l]).as_rotvec()]
            proxy=correction@bank['J']
            info.append(dict(step=int(l),xyz=field(u[l]),to_train_deg=field(angle(med,r[l])),
                to_first_deg=field(angle(ref,r[l])),uv_delta=field(proxy),
                projected_norm=field(np.linalg.norm(duv+proxy))))
        out.append(dict(close=int(w),offset=field(duv),ncc=field(hit[2]),samples=info))
    ref=d['sent'][:,:6]
    delta=np.rad2deg(sent-ref)
    if mode=='M4':assert np.max(abs(delta))<1.e-5
    first=starts[1]-1
    return dict(n=len(sent),max_gap_deg=round(float(max(gaps)),4),max_speed=round(float(max(step)),5),
                max_delta=round(float(np.max(abs(delta))),6),events=events,grip_diff=0,
                dy=field(u[first,1]-d['x'][0,1]),early=field(u[first]-d['x'][0]),
                transition=stat(np.max(abs(delta[starts[1:]]-delta[starts[1:]-1]),axis=1)),
                handle=out,mix=round(float(ctl.bias),5),initial=ctl.initial)
def check_observer():
    def simulate(values):
        w=OpenObserver()
        return [r for t,goal,mm,s in values if (r:=w.update(t,goal,int(s*1e9),mm,0,64))]
    stuck=[(0.,55,38.,0.),(1.,55,38.,1.),(1.5,55,38.,1.49),(3.,55,38.,2.8)]
    assert simulate(stuck)==[('edge',55),('refresh',55)]
    assert simulate(stuck[:1]+[(1.,55,43.,.99)]+stuck[2:])==[('edge',55)]
    assert simulate(stuck[:1]+[(2.,55,38.,0.)])==[('edge',55)]
    assert simulate(stuck[:1]+[(.1,5,38.,.09),(2.,5,38.,1.9)])==[('edge',55),('edge',5)]
    assert simulate(stuck[:1]+[(.1,5,38.,.09),(.2,55,37.,.19)])==[('edge',55),('edge',5),('edge',55)]
if __name__=='__main__':
    check_observer()
    bank=dict(np.load(root/'bank.npz'))
    results=[]
    for k in range(1,5):
        pack=stream(k,bank)
        row={}
        for mode in ['M4','common','coord','aligned','M5']:
            try:row[mode]=full(pack,bank,mode)
            except TargetGuardFault as e:
                if mode in ('M4','M5'):raise
                row[mode]=dict(fault=str(e))
        results.append(row)
        print(k,row['M5']['max_gap_deg'],row['M5']['dy'],flush=True)
    dump('continuous.json',results)
