"""Paired archive replay, real timing cutoffs, and deletion of an isolated camera frame."""
from prepare import *
import numpy as np
import cv2,torch

@torch.inference_mode()
def main(station,trial,work):
    sys.path.insert(0,str(trial))
    sys.path.insert(1,str(station))
    from i1_native_can import bounded_i1_target
    from b3_state5_policy import DrawerPredictor
    from i1_eef_ik import fk
    from reacquire import Reacquire
    from i1_schedule import latest_window,seq_of,stamp_of
    cv2.setNumThreads(1);torch.set_num_threads(2)
    p=ready(station,trial,work)
    net=DrawerPredictor(p)
    prior=read(station/'profiles.json')[KEY]
    logs=station.parent/'policy_runs'
    files=sorted(f for f in logs.glob('*_'+KEY+'.jsonl') if '20261213_230114'<=f.name[:15]<='20261214_131912')
    assert len(files)==6
    x,y=read(work.parent.parent/'b3_drawer_staged_20261213/index.json')['data']['axis']
    B=np.array([[x,y,0],[-y,x,0],[0,0,1]])
    result=[]
    for no,f in enumerate(files,1):
        def rows(path):return [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]
        ev=rows(f)
        assert ev[0]['policy']==prior
        sent=[r for r in ev if r.get('sent') and r.get('mode')=='execute']
        root=f.with_suffix('')
        obs={r['stamp']:r for r in rows(root/'inputs.jsonl') if r['mode_at_query']=='execute'}
        def camera(r):
            return tuple(r['cameras'][k] for k in ('external','wrist'))
        images={}
        def window(r):
            return [camera(k) for k in r['window']]
        def query(r,prev,ack,rec=None):
            frames=[]
            for u in r['window']:
                name=u['images']['model']
                if name not in images:
                    im=cv2.imread(str(root/name))
                    images[name]=np.stack(np.split(im[:,:,::-1],2,axis=1))
                frames.append(images[name])
            w=window(r)
            q=dict(q=r['q'],execution=1,mode_at_query='execute',previous_sent=prev,previous_stamp=ack,
                   state_rows=r['plan']['state_rows'],real_window_recovery=rec)
            return net.predict_window(np.stack(frames),q,[stamp_of(z) for z in w],[seq_of(z) for z in w])
        net.reset_history()
        prev,ack=sent[0]['q'],None
        maxerr=0.
        new=[]
        first=next((j for j,r in enumerate(sent) if r['pika_target_mm']==30),None)
        # No observed open-to-close transition if the very first command was already closed.
        h=next((j for j,r in enumerate(sent) if first is not None and first>0 and j>=first and r['q'][6]<=32),None)
        for j,r in enumerate(sent):
            u=obs[r['stamp']]
            pred=query(u,prev,ack)
            z=net.trace
            for k in ('offset','recomputed','prior_steps','prior_close_features','policy_stage','jaw_intent','jaw_plan'):
                assert u['plan'][k]==z[k],(no,j,k,u['plan'][k],z[k])
            assert pred[6]==r['pika_target_mm']==(30 if z['jaw_intent'] in ('CLOSE','HOLD') else 55)
            if z['policy_stage']=='J35':
                maxerr=max(maxerr,float(np.max(np.abs(np.array(pred[:6])-u['p'][:6]))))
            new.append(pred);prev,ack=pred,u['stamp']
        assert maxerr<1e-5,maxerr
        pts=lambda q:fk(np.asarray(q)[:,:6])[0]@B.T
        pos=pts([r['q'] for r in sent])
        orig=pts([obs[r['stamp']]['p'] for r in sent])
        fit=pts(new)
        blocks=[]
        if h is not None:
            for k in range(h,len(sent)-7):
                z=sent[k]['i1_plan']
                if z['offset']!=0 or z['chunk_stamp']!=sent[k+7]['i1_plan']['chunk_stamp'] or sent[k+7]['i1_plan']['offset']!=7:continue
                assert all(q[6]==30 for q in new[k:k+8])
                blocks.append(dict(step=k+1,old=(orig[k+7]-pos[k]).round(3).tolist(),
                                   new=(fit[k+7]-pos[k]).round(3).tolist()))
        tail=None
        k=len(sent)-1-sent[-1]['i1_plan']['offset']
        if h is not None and k>=h and len(sent)-k<8 and all(q[6]==30 for q in new[k:]):
            tail=dict(step=k+1,n=len(sent)-k,old=(orig[-1]-pos[k]).round(3).tolist(),
                      new=(fit[-1]-pos[k]).round(3).tolist())
        # Counterfactual requests through the existing station's pure target function.
        # Use recorded feedback and time; propagate previous bounded reference only.
        projection=[]
        changed=0
        baseline_error=0.
        if blocks or tail:
            check=blocks+([tail] if tail else [])
            start=check[0]['step']-1
            last=sent[start-1]['sent']
            adjusted=[]
            for j in range(start,len(sent)):
                r=sent[j]
                dt=(r['mono_ns']-sent[j-1]['mono_ns'])/1e9
                def limit(target,prev):
                    return bounded_i1_target(target,r['measured_at_send'],prev,dt,b3_tracking=True,arm_only=True)
                base=limit(r['ode_raw_target'],sent[j-1]['sent'])
                baseline_error=max(baseline_error,float(np.max(np.abs(np.asarray(base)-r['sent'][:6]))))
                target=limit(new[j],last)
                last=list(target)+[new[j][6]]
                adjusted.append(last)
                changed+=int(max(abs(u-v) for u,v in zip(new[j][:6],target))>1.e-6)
            assert baseline_error<1e-5,baseline_error
            endpts=pts(adjusted)
            for v in check:
                j=v['step']-1
                n=v.get('n',8)
                alt=(endpts[j+n-1-start]-pos[j]).round(3).tolist()
                base=(pts([sent[j+n-1]['sent']])[0]-pos[j]).round(3).tolist()
                projection.append(dict(step=j+1,n=n,old=base,new=alt))
        cut=None
        end=list(obs.values())[-1]
        if not end['plan']['ready']:
            source=Reacquire()
            previous_window=window(obs[sent[-1]['stamp']])
            group=[list(k) for k in zip(*previous_window)]
            assert len(source.choose(group,(0,0)))==8
            previous=seq_of(previous_window[-1])
            gaps=[]
            for idx,name in enumerate(('external','wrist')):
                last=end['cameras'][name]
                stream=rows(root/f'camera_timing_{name}.jsonl')
                frames=[a for a in stream if a['kind']=='frame' and group[idx][-1]['host_monotonic_ns']<=a['host_monotonic_ns']<=last['host_monotonic_ns']]
                assert frames[0]['sequence']==previous[idx] and frames[-1]['sequence']==last['sequence']
                group[idx].extend(frames[1:])
                for a,b in zip(frames,frames[1:]):
                    if b['device_frame_counter']-a['device_frame_counter']>1:
                        gaps.append([name,a['device_frame_counter'],b['device_frame_counter']])
            assert len(gaps)==1 and len(latest_window(group,previous))==1
            assert not source.choose(group,previous) and source.pending is not None
            cut=dict(missing=gaps[0],real_suffix=1,recovery_observed=False,outputs_after_break=0)
        # For post-stage
        # tests delete an internal frame before a recorded complete suffix.
        recover=[]
        choices={1:[35,130],2:[42],3:[25],4:[89],5:[],6:[76]}[no]
        inputs=[obs[r['stamp']] for r in sent]
        for k in choices:
            for side in (0,1):
                net.reset_history()
                prev,ack=sent[0]['q'],None
                for u in inputs[:k]:
                    prev=query(u,prev,ack);ack=u['stamp']
                stage=net.trace['policy_stage']
                a=inputs[k-1]
                g=[list(v) for v in zip(*window(a))]
                source=Reacquire()
                assert len(source.choose(g,(0,0)))==8
                last_seq=seq_of(camera(a))
                for j in range(k,k+9):
                    pair=camera(inputs[j])
                    for side2 in (0,1):
                        if j!=k or side!=side2:g[side2].append(pair[side2])
                    picked=source.choose(g,last_seq)
                    if j<k+8:assert not picked,(no,k,j)
                assert [seq_of(z) for z in picked]==[seq_of(z) for z in window(inputs[k+8])]
                assert len(picked)==8 and source.recovery and stamp_of(picked[0])>inputs[k]['stamp']
                query(inputs[k+8],prev,ack,source.recovery)
                assert net.trace['offset']==0 and net.trace['solve_reason']=='fresh_after_gap'
                assert net.trace['policy_stage']==stage
                recover.append(dict(drop=k+1,side=side,return_step=k+9,stage=stage,
                    gap_ms=round((inputs[k+8]['stamp']-ack)/1e6,2)))
        row=dict(run=no,steps=len(sent),post=sum(obs[r['stamp']]['plan']['policy_stage']=='post' for r in sent),
                 opened=sum(a[6]==55 for a in new),closed=sum(a[6]==30 for a in new),front_max_rad=maxerr,cut=cut,
                 first=first+1 if first is not None else None,after_narrow=blocks,tail=tail,bounded=projection,changed_steps=changed,base_error=baseline_error,injections=recover,
                 log_sha=digest(f),inputs_sha=digest(root/'inputs.jsonl'))
        result.append(row)
        print(no,len(sent),len(blocks),[b['new'][0] for b in blocks][:8],len(recover),flush=True)
        save(work/'partial_field.json',result)
    save(work/'field.json',result)
if __name__=='__main__':main(*map(Path,sys.argv[1:4]))
