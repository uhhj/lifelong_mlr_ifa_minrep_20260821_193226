"""M4 live runs: shadow outputs, actual writes, and mechanical feedback."""
from inputs import *
import time,hashlib
key='I2-Drawer-J35-E03-M4-5-20261217'
files=[f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[9:15] in ['154455','154701','154754','154856']]

def audit(f,k):
    t,q,p,x,c,g,a,h=calc(f)
    r,start,_,_=get(f)
    wall=(r[0]['wall_ns']+start['mono_ns']-r[0]['mono_ns'])*1e-9
    pol=r[0]['policy']
    assert pol['duration']==23 and pol['gripper_close_mm']==5 and pol['gripper_open_mm']==55
    assert r[0]['gripper_transport']['opcode']=='0x17'
    plans=[v['plan'] for v in h]
    assert all(u['policy_stage']=='M4' for u in plans)
    assert all(e['pika_target_mm']==e['p'][6] for e in a)
    assert np.array_equal(g,np.r_[0,np.flatnonzero(np.diff(p[:,6]))+1])
    assert all(a[i]['pika_17_dispatch']['sent_mm']==p[i,6] and
               a[i]['pika_17_dispatch']['usb_written_ns'] is not None for i in g)
    assert all(bool(b['pika_write_sent'])==(b['pika_17_dispatch']['usb_written_ns'] is not None)for b in a)
    old=np.array([v['m3_closed'][v['offset']]for v in plans])
    new=p[:,6]==5
    assert np.array_equal(new,[v['close_score'][v['offset']]>.5 for v in plans])
    oldedges=np.flatnonzero(np.diff(old.astype(int),prepend=0))
    motor=np.asarray(rd(f.with_suffix('')/'pika_motor_history.json')['rows'])
    stamps=np.array([e['gripper_at_image']['stamp_ns']for e in a])
    def pt(j):
        return [int(j),round(t[j],4),field(q[j,6]),field(x[j]),int(c[j])]
    def summary(closed,i):
        opened=~closed[i:]
        hits=np.flatnonzero(opened)+i
        ordered=np.r_[0,np.flatnonzero(np.diff(opened.astype(int)))+1,len(opened)]
        spans=[t[min(i+b,len(t)-1)]-t[i+a]for a,b in zip(ordered,ordered[1:]) if opened[a]]
        return dict(first=pt(hits[0])if len(hits)else None,open_steps=int(opened.sum()),
            reclose=int(((~opened[1:])&opened[:-1]).sum()),longest=round(float(max(spans or [0])),4))
    def write(i):
        ns=a[i]['pika_17_dispatch']['usb_written_ns']
        return pt(i)+[int(p[i,6]),round((ns-a[i]['send_started_ns'])*1e-6,3)]
    def grasp(i,end):
        z=np.arange(i,end)
        at=z[np.argmin(abs(q[z,6]-16))]
        return dict(at16=pt(at),low=field(q[z,6].min()),during=pt(i+16),
            last=pt(end-1),at=pt(i),initial_angles=field(np.rad2deg(q[i,:6])),
            delta=field(x[at]-x[i]),min_current=int(min(c[z])))
    def opening(i,end):
        delta=q[i:end,6]-q[i,6]
        def delay(hit):
            inds=np.flatnonzero(hit)
            return round(t[i+inds[0]]-t[i],4)if inds.size else None
        return dict(plus5_s=delay(delta>=5),to50_s=delay(q[i:end,6]>=50),span=stat(q[i:end,6]),
            current=stat(c[i:end]),n=end-int(i),writes=int(np.sum((g>=i)&(g<end))))
    seq=np.array([[v['window'][-1]['cameras'][n]['sequence']for n in ['external','wrist']]for v in h])
    gaps=np.flatnonzero((np.diff(seq,axis=0)>1).any(1))+1
    out=dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),time=time.strftime('%H:%M:%S',time.localtime(wall)),
        n=len(t),stop=r[-1]['detail'],last=pt(len(t)-1),initial=pt(0),writes=[write(j)for j in g],
        old_edges=oldedges.tolist(),first_grasp=grasp(g[1],g[2]),
        first_open=opening(g[2],int(g[3]) if len(g)>3 else len(t)),motor_n=len(motor),
        motor_span=round((motor[-1,0]-motor[0,0])*1e-9,4),motor_width=stat(motor[:,1]),motor_current=stat(motor[:,4]),
        status=np.unique(motor[:,5]).astype(int).tolist(),motor_speed=stat(motor[:,3]),voltage=stat(motor[:,6]),
        sequence_skips=field(t[gaps]),missing=sum(bool(j['missing_state_indices'])for j in plans),
        observed_width_stamps=len(np.unique(stamps)),replans=dict(collections.Counter(j['solve_reason']or'reuse'for j in plans)))
    if k in [1,4]:
        i=g[4]
        out.update(held=stat(q[g[1]+26:g[2],6]),handle_dy=field(x[g[1],1]-x[g[2],1]),
            before=stat(c[g[3]+30:i]),width_before=stat(q[g[3]+30:i,6]),
            cube_open=opening(i,len(t)),peak=field(x[g[3]:i,2].max()),
            m3=summary(old,g[3]),m4=summary(new,g[3]),
            fresh_after_write=int(len(np.unique(stamps[i:]))),last_feedback_ms=round((a[-1]['send_started_ns']-stamps[-1])*1e-6,3),
            late_mix=stat([u['release_mix'][u['offset']]for u in plans[i+10:]]))
    else:
        out['attempts']=[]
        for b,e,end in zip(g[1::2],g[2::2],list(g[3::2])+[len(t)]):
            j=int(e+np.argmin(x[e:end,1]))
            row=dict(closure=grasp(b,e),reopen=opening(e,int(end)),retreat=pt(j),
                max_raise=field(x[e:end,2].max()-x[e,2]),outward=field(x[e,1]-x[j,1]),
                shadow_closed=int(old[e:end].sum()),changed=int((old[e:end]!=new[e:end]).sum()),
                empty_at_open=round(plans[e]['handle_scores'][2],4),
                post_before_and_after=[[int(i),round(plans[i]['m3_post_weight'],4),round(plans[i]['post_weight'],4),
                  field(plans[i]['handle_scores'])]for i in (e-8,e,e+8,e+16,e+32,e+40,e+48)if i<end])
            out['attempts'].append(row)
    return out
if __name__=='__main__':
    data=[audit(f,k)for k,f in enumerate(files,1)]
    print(json.dumps(data,ensure_ascii=False))
