"""Jaw telemetry visibility, isolated readings and alignment of release and arm motion."""
from common_steady import *

def audit():
    runner=(s/'runner.py').read_text()
    assert "if was_active and i1_pika_usb17 and profile.get('wrist_approach'):" in runner
    limits=(s/'bus.py').read_text()
    assert 'if not 0 <= measured[6] <= gripper_max_width_mm:' in limits
    out=[]
    for i in [0,1,2,3,4,7]:
        b=Trial(i)
        rows=b.inputs()
        k=load_at(b)
        stop=opened(b,k)
        j=min(b.n-1,stop)
        spikes=[]
        for u in range(1,b.n-1):
            if abs(b.m[u,6]-b.m[u-1,6])>20 and abs(b.m[u,6]-b.m[u+1,6])>20:
                spikes.append(dict(index=u,rel_to_close_s=rnd(b.t[u],4),
                   width_at_send=rnd(b.m[u-1:u+2,6],4),width_in_model=rnd(rows[u]['plan']['state_rows'][-1][6],4),
                   cmd=rnd(b.u[u,6]),sensor_period_ms=rnd(np.diff([a['measured_at_send_ns']['gripper_ns']for a in b.a[u-1:u+2]])/1e6,3)))
        after=None
        if stop<b.n:
            end=next((u for u in range(stop+1,b.n) if b.u[u,6]!=55),b.n)
            wr=b.a[stop]['pika_17_dispatch']['usb_written_ns']
            a=b.m[stop:end,6]
            def lag(width):
                v=next((u for u in range(stop,end) if b.m[u,6]>=width and b.a[u]['measured_at_send_ns']['gripper_ns']>=wr),None)
                if v is None:return None
                return rnd((b.a[v]['measured_at_send_ns']['gripper_ns']-wr)/1e9,4)
            after=dict(width_max_at_send=rnd(a.max(),3),to20=lag(20),to50=lag(50),final_at_send=rnd(a[-1],3),
                       travel_between_dispatch_samples=rnd(b.mx[end-1]-b.mx[stop],3),
                       elapsed_dispatch_samples=rnd(b.tm[end-1]-b.tm[stop],3),duration_to_end_s=rnd((b.end['mono_ns']-wr)/1e9,3))
        out.append(dict(id=i,wrist_approach=bool(b.header['policy'].get('wrist_approach')),
                        has_motor_trace=(b.path.with_suffix('')/'pika_motor_history.json').exists(),
                        spikes=spikes,hold_delta_dispatch_samples=rnd(b.mx[j]-b.mx[k],3),
                        load_s=rnd(b.t[k],4),closing_toggle_count=int(np.sum(np.diff(b.u[b.c:k+1,6])!=0)),
                        release=after))
    return dict(usb_sha=digest(s/'pika_usb17.py'),driver_sha=digest(s/'pika17_guard/boundary.py'),records=out)
if __name__=='__main__':show(audit())
