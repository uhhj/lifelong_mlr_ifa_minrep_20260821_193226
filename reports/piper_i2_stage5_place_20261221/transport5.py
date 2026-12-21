"""Read only archived host write times and electrical telemetry. Never open a physical port."""
from stream5 import *
from observed5 import keys,HASH
from i2_m6_motion import split_goal
from i2_m5_motion import OpenObserver
def sent_rows(i):
    f,=LOGS.glob(keys[i]+'_*I2-*.jsonl')
    assert sha(f)==HASH[i]
    return [z for r in f.open('rb')if r.strip()and(z:=json.loads(r)).get('sent')],f.with_suffix('')
def response(i):
    m,p=sent_rows(i)
    b=cached(i)
    first=next(j for j in range(1,len(m))if m[j-1]['sent'][6]==30 and m[j]['sent'][6]==55)
    nxt=next(j for j in range(first+1,len(m)) if m[j]['sent'][6]!=55)
    r=m[first]
    def write(z):
        return z['pika_17_dispatch']['usb_written_ns']
    t0=write(r);t1=write(m[nxt])
    assert r['pika_17_dispatch']['sent_mm']==55
    t=np.asarray([s['measured_at_send_ns']['gripper_ns']for s in m])
    sel=np.flatnonzero((t>=t0)&(t<t1));w=b['meas'][:,6];current=b['grip_ma']
    sub=dict(send_to_host_ms=(t0-r['send_started_ns'])*1.e-6,pred_to_host_ms=(t0-r['mono_ns'])*1.e-6,image_to_host_ms=(t0-r['stamp'])*1.e-6,
        age_ms=(t0-t[first])*1.e-6,at=first,end=nxt,goal=m[nxt]['sent'][6],duration=(t1-t0)*1.e-9,width=w[first],
        reached50=None,positive_mm=None,peak=w[sel].max(),last=w[nxt],first_after=(t[sel[0]]-t0)*1.e-6,
        reissued=sum(s['m5_open_event']=='refresh' for s in m[first:nxt]))
    for name,val in [('positive_mm',w[first]+1.),('reached50',50.)]:
        ab=sel[w[sel]>=val]
        if len(ab):sub[name]=(t[ab[0]]-t0)*1.e-9
    if i<2:
        assert all(z['i1_plan']['m5_weight']==0 for z in m)
        q=p/'pika_motor_history.json'
        packet=read(q)
        assert packet['columns'][:6]==['ns','signed_mm','position_rad','speed_raw','current_mA','status']
        a=np.array(packet['rows'])
        g=a[(a[:,0]>=t0)&(a[:,0]<t1)];before=a[(a[:,0]>=t0-500000000)&(a[:,0]<t0)]
        tail=a[a[:,0]>=t1]
        sub['electrical']=dict(raw_sha=sha(q),samples=len(g),first_ms=(g[0,0]-t0)*1.e-6,
            before_mA=np.median(before[:,4]),mA=np.median(g[:,4]),status=np.unique(g[:,5]),
            positive_mA=np.sum(g[:,4]>0),width_span=np.ptp(g[:,1]),speed_peak=np.max(abs(g[:,3])),
            width_last=tail[-1,1],tail_mA=tail[-1,4])
    return sub
def jaw(b,i,p,x):
    m,_=sent_rows(i)
    obs=OpenObserver();prior=None;log=[];mismatch=0
    for j,(row,goal_mm) in enumerate(zip(m,p[:,6])):
        if j<=x['pick']:part=b['phase'][j]
        else:part={30:5,55:6,5:7}[int(goal_mm)]
        goal=split_goal(55 if goal_mm>=50. else 5,prior,part,30)
        mismatch+=int(goal_mm!=goal)
        r=row['gripper_at_image']
        e=obs.update(row['send_started_ns']*1.e-9,goal,r['stamp_ns'],row['q'][6],r['current_ma'],r['status'])
        if e is not None:log.append([j,int(goal),e[0]])
        prior=goal
    return dict(events=log,mismatched=mismatch)
def main():
    init();state()
    protocol=(S/'pika_usb17.py').read_text()
    assert 'if os.write(self.fd, packet) != len(packet):'in protocol and 'return time.monotonic_ns()'in protocol
    out('transport',dict(broker=sha(S/'pika_usb17.py'),observer=sha(S/'i2_m5_motion.py'),
        runner=sha(S/'runner.py'),phase=sha(S/'i2_m6_motion.py'),cases=[response(i)for i in range(3)]))
    emit('pass')
if __name__=='__main__':main()
