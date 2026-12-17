"""Measure timing, gripper response, and phase scores for three M3 executions."""
from inputs import *
import time,hashlib
key='I2-Drawer-J35-E03-M3-5-20261217'
def trials():
    return [f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[:15] in ['20261217_150612','20261217_150738','20261217_150856']]

def audit(f):
    t,q,p,x,c,g,a,h=calc(f)
    r,start,_,_=get(f)
    wall=(r[0]['wall_ns']+start['mono_ns']-r[0]['mono_ns'])*1e-9
    assert r[0]['policy']['duration']==23
    assert all(h[i]['plan']['policy_stage']=='M3' and a[i]['pika_target_mm']==p[i,6] for i in range(len(t)))
    assert all(a[i]['pika_17_dispatch']['sent_mm']==p[i,6] for i in g)
    assert np.array_equal(g,np.r_[0,np.where(np.diff(p[:,6]))[0]+1])
    def point(i):
        plan=h[i]['plan']
        return [int(i),round(float(t[i]),4),int(p[i,6]),field(q[i,6]),field(x[i]),int(c[i]),round(plan['post_weight'],3)]
    seq=np.array([[v['window'][-1]['cameras'][k]['sequence'] for k in ['external','wrist']]for v in h])
    motor=rd(f.with_suffix('')/'pika_motor_history.json')['rows']
    b=dict(execution=time.strftime('%H:%M:%S',time.localtime(wall)),end=r[-1]['detail'],steps=len(t),
        sha256=hashlib.sha256(f.read_bytes()).hexdigest(),edges=[point(i) for i in g],last=point(len(q)-1),
        missing=sum(bool(j['plan']['missing_state_indices']) for j in h),
        replans=dict(collections.Counter(j['plan']['solve_reason'] or 'reuse' for j in h)),
        sequence_skips=(np.diff(seq,axis=0)>1).sum(0).tolist(),
        max_step_ms=field(np.diff(t).max()*1000),max_width_mm=field(max(q[:,6])),
        motor_count=len(motor),outliers=sum(not 0<=row[1]<=90 or abs(row[4])>10000 for row in motor),
        goal=field(h[0]['plan']['cube_goal_xy']),initial=field(h[0]['plan']['initial_uv']))
    if len(q)<300:
        b.update(first_min=field(min(q[g[1]:g[2],6])),min_at=point(g[1]+np.argmin(q[g[1]:g[2],6])),
            samples=[point(i) for i in range(80,221,8)])
    else:
        grip,release,cube=g[1:4]
        delay=lambda offset:round(float(t[np.flatnonzero(q[release:,6]>=q[release,6]+offset)[0]+release]-t[release]),3)
        e=np.searchsorted(t,18.5)
        b.update(held=stat(q[grip+26:release,6]),handle_y=field(x[grip,1]-x[release,1]),
            open_2mm_s=delay(2),open_20mm_s=delay(20),open_40mm_s=delay(40-q[release,6]),
            cube_pulses=[round(float(t[j]-t[i]),4)for i,j in zip(g[4::2],g[5::2])],
            cube_open_steps=int((p[cube:,6]==55).sum()),height=field(max(x[cube:,2])),
            cube_width=stat(q[cube+30:,6]),last_span=field(np.ptp(x[e:],axis=0)),
            release_current=stat(c[500:]),hold_current=stat(c[400:480]),
            nearby=point(np.argmin(np.linalg.norm(x[cube:,:2]-np.array(b['goal']),axis=1))+cube),
            last_phases=[[i,round(t[i],3),field(x[i]),field(q[i,6]),*[round(float(v),3)for v in [h[i]['plan']['cube_phase'][6],h[i]['plan']['phase_weights'][6],np.mean(h[i]['plan']['close_score'])]]]for i in range(480,609,8)])
    return b
u=np.array([m['second'][-1]for m in train])
result=dict(sessions=[audit(f)for f in trials()],train=dict(release_xyz=stat(positions(u)),width_at=stat(state[u,6].astype(float)),width_12_before=stat(state[u-12,6].astype(float)),width_12_after=stat(state[u+12,6].astype(float)),first_xyz=stat(cp),start_width=stat(state[starts,6].astype(float)),cube_approach_xyz=stat(positions([m['second'][0]for m in train]))))
print(json.dumps(result,ensure_ascii=False))