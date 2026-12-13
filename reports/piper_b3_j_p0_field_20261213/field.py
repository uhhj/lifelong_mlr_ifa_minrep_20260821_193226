from archives import *
def actual():
    result=[]
    for k,(p,e) in enumerate(runs()):
        s,t0,wall,t,saved,data,pl,q,m,r,f=events_data(p,e)
        assert e[-1]['outcome']=='aborted' and 'STOP' in e[-1]['detail']
        assert all(v['advance']==1 and v['offset']==i%8 and v['recomputed']==(i%8==0)
                   for i,v in enumerate(pl))
        assert all(v['ready'] and not v['missing_state_indices'] for v in pl)
        feedback=[data[z['stamp']] for z in s]
        for w in feedback:
            assert len(w['window'])==8
            for cam in ['external','wrist']:
                ids=[z['cameras'][cam]['sequence'] for z in w['window']]
                assert np.all(np.diff(ids)==1)
        prev=[]
        for i,z in enumerate(pl):
            if k:
                if z['recomputed']:
                    feats=[2*sum(prev[-n:])/n for n in [1,8,24,48]]
                assert z['prior_close_features']==feats and z['prior_steps']==min(len(prev),48)
            prev.append(z['jaw_intent'] in ('CLOSE','HOLD'))
        assert all((v['pika_target_mm']==30)==flag for v,flag in zip(s,prev))
        writes=[i for i,z in enumerate(s) if z['pika_write_sent']]
        assert writes==[0]+[i for i in range(1,len(s)) if f[i,6]!=f[i-1,6]]
        assert e[0]['gripper_transport']['opcode']=='0x17'
        xyz,R=poses(m)
        raw=poses(r)[0]
        sent=poses(f)[0]
        if k==0:
            reference=xyz[93]
            ref_xyz=xyz[:94]
            ref_R=R[93]
            q0=m[0]
        ax=(xyz-reference)@P
        reference_error=np.linalg.norm(ax,axis=1)
        ideal=np.argmin(reference_error)
        modes=np.flatnonzero(np.array(prev))
        idx=int(modes[0]) if len(modes) else None
        n=int(np.argmin(abs(ax[:,0])))
        def sample(i):
            return dict(index=int(i),at=round(float(t[i]),4),out_side_z=brief(ax[i]),
                        separation=round(float(reference_error[i]),2),
                        rotation=round(float(rot(R[i],ref_R)),2),
                        width=round(float(m[i,6]),2))
        points=[]
        for end in [7,15,23,31,39,47]:
            anchor=poses(q[end-7])[0]
            points.append([round(float(((tr[end]-anchor)@P)[1]),3) for tr in [raw,sent,xyz]])
        detail=dict(clock=time.strftime('%H:%M:%S',time.localtime(wall)),weight=e[0]['policy']['sha256'],
                    steps=len(s),blocks=sum(v['recomputed'] for v in pl),duration=round(float(t[-1]),4),
                    log=sha(p),inputs=sha(p.with_suffix('')/'inputs.jsonl'),
                    status='operator_stop_ack',window_issues=0,
                    initial_joint_max_deg=round(float(np.rad2deg(abs(m[0,:6]-q0[:6])).max()),4),
                    start_diff_mm=round(float(np.linalg.norm(xyz[0]-ref_xyz[0])),4),
                    start_width=round(float(m[0,6]),3),end_width=round(float(m[-1,6]),3),
                    width_at_24=round(float(m[24,6]),3),
                    close=sample(idx) if idx is not None else None,closed_steps=len(modes),
                    reopens=sum(a and not b for a,b in zip(prev,prev[1:])),
                    approach_ref=sample(n),closest=sample(ideal),
                    first6_side_raw_sent_measured=points,
                    max_raw_sent_early_mm=round(float(np.linalg.norm((raw-sent)[:48],axis=1).max()),3),
                    max_raw_sent_mm=round(float(np.linalg.norm(raw-sent,axis=1).max()),3),
                    width_writes=len(writes),history_clear_at_start=not any(pl[0].get('prior_close_features',[])),
                    camera_skew_median_ms=round(float(np.median([abs(h['skew_ns']) for h in feedback]))*1e-6,2),
                    camera_to_send_ms=brief(np.percentile([(v['send_started_ns']-v['stamp'])*1e-6 for v in s],[50,95])),
                    timeline=[sample(i) for i in list(range(0,len(s)-1,8))+[len(s)-1]])
        detail['early_side_48']=sample(48)
        detail['side_shift48']=round(float(ax[48,1]-ax[0,1]),2)
        result.append(detail)
    return result

if __name__=='__main__':
    print(json.dumps(dict(runs=actual(),axis=A.tolist())))
