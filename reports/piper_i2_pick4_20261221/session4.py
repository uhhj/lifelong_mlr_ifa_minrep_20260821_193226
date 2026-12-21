"""Replay logged images, unmodified parent features, streamed head and Session with memory sinks."""
from stream4 import *
from diagnostic4 import shadow,signal
from field_cache import scan_record,RECORDS
from types import SimpleNamespace as NS
from unittest.mock import patch
import runner
def confirm(i,b,d,net,offline,control):
    # Session is never handed a physical endpoint.
    sent=[];goals=[];writes=[];trace=[];results=[]
    state=NS(active=True,ready=lambda t:None,observation_sample=lambda t:(observed,row['measured_at_send_ns']))
    arm=NS(command=lambda a,receipts:sent.append(a))
    app=control.Session(state,arm,lambda e:None,0,b3_tracking=True,profile=profile)
    app.gripper=NS(move=lambda goal:writes.append(goal)or now)
    assert app.m6 and app.i1_pika_usb17 and app.profile['duration']==30
    net.reset();vis=hashlib.sha256();overhead=[]
    ref=array(offline['sent'])
    for j,(start,args,row,query)in enumerate(scan_record(i)):
        now=row['mono_ns'];observed=row['measured_at_send']
        if not j:
            app.started=app.last_sent=start['mono_ns'];app.previous=start['initial']
        app.beat=now;app.requested=row['stamp'];app.previous=b['previous'][j].tolist()
        pixels=args[0];vis.update(pixels.tobytes())
        t=time.perf_counter_ns()
        if net.initial is None:net.initial=goal_uv(pixels[:,0],net.norm)
        ct=current_target(pixels[-1,0],net.initial,net.norm);eye=wrist(pixels[-1,1])
        axes,c,part,z=net.step(*packed(b,j)[:6],ct,eye)
        if z is not None:overhead.append((time.perf_counter_ns()-t)/1.e6)
        assert np.array_equal(ct,array(b['top'][j])) and np.array_equal(eye,array(b['hand'][j]))
        assert (z is not None)==d['active'][j] and c==int(offline['code'][j])
        req=axes.tolist()+[float(MM[c])]
        msg=signal(row,req,part)
        with patch.object(control,'time',NS(monotonic_ns=lambda:now)):
            answer=app.prediction(msg,now)
        assert answer and answer['sent']==sent[-1][:6]+[req[6]] and sent[-1][6]==0.
        assert answer['pika_17_dispatch']['intent_mm']==req[6]
        goals.append(req[6]);results.append(answer['sent'])
        if answer['pika_write_sent']:trace.append([j,req[6]])
    assert vis.hexdigest()==RECORDS[i][4]and len(results)==len(ref)
    diff=np.max(abs(np.asarray(results)[:,:6]-ref[:,:6]))
    assert diff<.00002 and np.array_equal(goals,ref[:,6])
    assert not app.target_fault and not app.interrupted_send
    return dict(trial=i+1,verified=len(sent),before_owner=int((~d['active']).sum()),max_rad=float(diff),same_grip=True,
       replay_usb_writes=trace,stream_projection=digest(np.array(results)),compute_p50_95_99_ms=np.percentile(overhead[5:],[50,95,99])if len(overhead)>5 else [])
def main():
    seed(47,False);torch.set_num_threads(1)
    source=audit();net=readout();rows=[]
    for i,d,b in samples():
        r=load(D/('fourth_%d.pt'%i))
        out=confirm(i,b,d,net,r,runner)
        rows.append(out);log(out)
    assert source==audit()
    save('session4',dict(rows=rows,station=source['station_digest'],hardware_commands=0,offline=True))
    log('PASS')
if __name__=='__main__':main()
