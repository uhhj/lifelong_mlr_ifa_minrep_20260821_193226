"""Recorded timing regression, no interface access. Test a device-frame gap on a separate intact suffix as well."""
from field import *
from wire import *
from i1_schedule import seq_of,stamp_of
from sensor41 import WidthHistory
from pika17_guard.boundary import width
from pika_usb17 import POSITION
import struct
class Source:
 def __init__(self,motor):self.m=motor;self.count=0;self.t=0
 def motor_history(self,after):
    x=[u for u in self.m if after<u[0]<=self.t]
    self.count+=len(x)
    return x
def linktest():
    a,b=socket.socketpair(type=socket.SOCK_SEQPACKET)
    with a,b:
        sizes=[]
        for n in [8191,8192,8193,16384,32768,90000]:
            raw=b'"'+b'9'*(n-2)+b'"'
            a.sendall(raw)
            assert len(recv_packet(b))==n-2
            sizes.append(n)
        # Oversize truncation and the original parser, isolated.
        a.sendall(b'"'+b'9'*8191+b'"')
        try:json.loads(b.recv(8192))
        except json.JSONDecodeError as exc:col=exc.colno
        else:raise AssertionError
    return dict(ok=sizes,old_column=col)
def telemetry(i):
    path=c.priv(i);d=path.with_suffix('')
    y=[x for x in map(json.loads,path.open()) if x.get('sent')]
    db={v['stamp']:v for x in (d/'inputs.jsonl').open('rb')if b'"execute"'in x and (v:=json.loads(x))['mode_at_query']=='execute'}
    motor=c.read(d/'pika_motor_history.json')['rows']
    src=Source(motor);s=Telemetry();rows=[];err=0
    for j,r in enumerate(y):
        v=db[r['stamp']];pl=v['plan'];meta=pl['state_feedback_ns']
        if not j or meta[0]['gripper_ns']-100000000<motor[0][0]:continue
        src.t=meta[-1]['gripper_ns']
        ref=[x for x in motor if meta[0]['gripper_ns']-100000000<x[0]<=src.t]
        q=dict(state_rows=pl['state_rows'],state_feedback_ns=meta,q=v['q'],feedback_ns=v['feedback_ns'],
             previous_sent=y[j-1]['sent'],previous_stamp=y[j-1]['stamp'],gripper_feedback=r['gripper_at_image'],execution=y[0]['mono_ns'],mode_at_query='execute')
        wh=WidthHistory()
        for x in ref:wh.ingest(x)
        old,fix=wh.frame(q,v['history'],meta)
        oldsize=len(json.dumps(dict(q,sync_motor=ref)))
        s.encode(q,src)
        assert for_model(q)['state_rows']==old['state_rows'] and q['sync_rows']==len(ref)
        rows.append([len(ref),oldsize,len(json.dumps(q))])
    delta=[abs(width(x[2])-x[1])for x in motor]
    assert max(delta)<1.e-6
    bad=[x for x in motor if x[1]<0]
    detail=dict(n=len(rows),prior_rows=sum(x[0]for x in rows),unique=src.count,median=np.median(rows,axis=0),max=np.max(rows,axis=0),
        negative=len(bad),raw_min=min(v[1]for v in motor),angle_min=min(v[2]for v in motor),width_error=max(delta))
    if i==3:
        first=next(j for j,r in enumerate(y) if r['sent'][6]==30)
        u=next(j for j in range(first,len(y))if y[j]['sent'][6]==55)
        z=next(j for j in range(u,len(y))if y[j]['measured_at_send'][6]>=50.)
        detail.update(release_latency=(y[z]['mono_ns']-y[u]['mono_ns'])*1e-9,attempts=sum(r['pika_write_sent']for r in y[u:z]),
          median_current=np.median([r['gripper_at_image']['current_ma'] for r in y[u:z]]))
    return detail
def windows(sim):
    d=c.priv(4).with_suffix('')
    v=[json.loads(b)for b in (d/'inputs.jsonl').open('rb') if b'"execute"'in b]
    tail=v[-1]['stamp']
    cameras=[]
    for role in ['external','wrist']:
        frames=[json.loads(t)for t in (d/('camera_timing_'+role+'.jsonl')).open()]
        cameras.append([r for r in frames if r['kind']=='frame' and -2500000000<r['host_monotonic_ns']-tail<=0])
    if sim:
        cameras[1].pop(-24)
        for f in cameras[1][-23:]:f['sequence']-=1
    events=sorted((r['host_monotonic_ns'],k,r)for k,group in enumerate(cameras)for r in group)
    ring=[[],[]];source=WindowSource();prev=(0,0);recovery=[];full=0
    for t,k,r in events:
        ring[k].append(r);ring[k]=ring[k][-16:]
        w=source.choose(ring,prev)
        if not w:continue
        prev=seq_of(w[-1])
        if len(w)!=8:continue
        for role in (0,1):assert np.all(np.diff([p[role]['device_frame_counter'] for p in w])==1)
        full+=1
        state=source.source.recovery
        if state:recovery.append(round((state['new_end']-state['last_prediction_stamp'])*1.e-6,2))
    return dict(full=full,recovered_ms=recovery,terminal_short=bool(source.source.pending),last_real=len(v[-1]['window']))
if __name__=='__main__':
    targets={str(g):width(struct.unpack('<Bf2s',POSITION[g])[1])for g in [5,30,55]}
    result=dict(socket=linktest(),hardware_writes=0,targets=targets,wire=[telemetry(i)for i in range(1,8)],actual=windows(False),injected=windows(True))
    write('transport',result);print(result['actual'],result['injected'])
