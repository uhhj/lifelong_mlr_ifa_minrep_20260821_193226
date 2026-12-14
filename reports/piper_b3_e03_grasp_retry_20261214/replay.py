"""Archival open-loop inference and the existing pure target math. No physical interface."""
from pathlib import Path
import time,json,sys
import numpy as np
import cv2,torch
from extract_pose import arrays,ROOT,read,sha

def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
def vec(x):return np.round(x,3).tolist()
def scalar(x):return round(float(x),4)
def frun(station,model,src,mm,mat,retry,geo):
    from i1_schedule import seq_of,stamp_of
    from i1_eef_ik import fk
    from i1_native_can import bounded_i1_target
    from bus import TargetGuardFault
    def xyz(row):return fk(np.asarray(row)[:6])[0]@mat
    model.geometry=geo;model.retry=retry
    model.targets[:]=model.post.targets[:]=[55,mm,mm,55]
    model.reset_history()
    f=src.with_suffix('')
    log=rows(src)
    b=[r for r in log if r.get('sent') and r['mode']=='execute']
    assert log[0]['policy']['gripper_close_mm']==mm
    obs={r['stamp']:r for r in rows(f/'inputs.jsonl') if r['mode_at_query']=='execute'}
    prev=b[0]['q'];ack=None
    images={}
    attempts=[];transitions=[];changes=[];blocks=[];carried=[];latencies=[]
    widths=[];limited=[];err=0.;post=False;before=0.;bounderr=0.;poststart=None
    sequence=[];retry_steps=0;intent_diff=0;angles=[];fault=None;oneshot=0
    for i,r in enumerate(b):
        z=obs[r['stamp']];plan=z['plan']
        pix=[];pairs=[]
        for frame in z['window']:
            name=frame['images']['model']
            if name not in images:
                im=cv2.imread(str(f/name))[:,:,::-1]
                images[name]=np.stack(np.split(im,2,axis=1))
            pix.append(images[name])
            pairs.append(tuple(frame['cameras'][n] for n in ['external','wrist']))
        query=dict(q=z['q'],mode_at_query='execute',execution=1,previous_sent=prev,previous_stamp=ack,state_rows=plan['state_rows'])
        if plan.get('real_window_recovery'):query['real_window_recovery']=plan['real_window_recovery']
        inputs=np.stack(pix),query,list(map(stamp_of,pairs)),list(map(seq_of,pairs))
        t=time.monotonic_ns()
        pred=model.predict_window(*inputs)
        dt=(time.monotonic_ns()-t)*1e-6
        s=model.trace;notes=s['grasp']
        assert len(pix)==8 and s['ready'] and np.isfinite(pred).all()
        if s['recomputed']:latencies.append(dt)
        if notes.get('observed_anchor'):retry_steps+=1
        if notes.get('phase_preserved'):carried.append(i+1)
        if notes.get('retry'):
            attempts.append(dict(step=i+1,width=scalar(r['q'][6]),distance=notes['scene_distance'],stamp=scalar((r['stamp']-b[0]['stamp'])/1e9)))
            assert s['policy_stage']=='J35' and s['prior_steps']==0
        if not i or transitions[-1][1]!=s['policy_stage']:transitions.append([i+1,s['policy_stage']])
        delta=float(np.max(np.abs(np.array(pred[:6])-z['p'][:6])))
        err=max(delta,err)
        if not retry and not geo:
            assert delta<1e-5 and plan['jaw_intent']==s['jaw_intent'] and plan['policy_stage']==s['policy_stage']
        if not post and s['policy_stage']=='post':post=True;poststart=i
        if not post:before=max(before,delta)
        intent_diff+=int(s['jaw_intent']!=plan['jaw_intent'])
        goal=pred[6]
        assert goal==(mm if s['jaw_intent'] in ('CLOSE','HOLD') else 55)
        if not i or goal!=widths[-1]:changes.append([i+1,int(goal)])
        widths.append(goal)
        if i:
            interval=(r['mono_ns']-b[i-1]['mono_ns'])/1e9
            def limit(v,last):return bounded_i1_target(v,r['measured_at_send'],last,interval,b3_tracking=True,arm_only=True)
            v=limit(r['ode_raw_target'],b[i-1]['sent'])
            bounderr=max(bounderr,max(abs(x-y) for x,y in zip(v,r['sent'][:6])))
            single=list(limit(pred,b[i-1]['sent']))
            oneshot+=1
            if fault is None:
                try:
                    limited=list(limit(pred,prev))
                    angles.append(max(abs(x-y) for x,y in zip(limited,prev[:6])))
                except TargetGuardFault as error:
                    fault=dict(step=i+1,error=str(error))
            if fault is not None:
                # End the recursive dry run on the first rejection. Only independent
                # teacher-forced predictions on original observations remain.
                limited=single
        else:limited=list(b[0]['sent'][:6])
        prev=(list(limited)+[goal]) if fault is None else list(r['sent']);ack=z['stamp']
        sequence.append([xyz(limited),xyz(r['sent']),xyz(r['q']),s['jaw_intent'],s['policy_stage']])
        if s['recomputed'] and post:
            blocks.append(dict(step=i+1,stage=s['policy_stage'],intent=s['jaw_intent'],
                solved_delta=notes.get('delta_mm_deg'),width=scalar(r['q'][6])))
    assert before<1e-5 and bounderr<1e-5,(before,bounderr)
    for j,g in enumerate(blocks):
        k=g['step']-1
        e=(blocks[j+1]['step']-2 if j+1<len(blocks) else len(b)-1)
        g.update(mode='recursive' if fault is None or e+1<fault['step'] else 'one_step',n=e-k+1,original=vec(sequence[e][1]-sequence[k][2]),candidate=vec(sequence[e][0]-sequence[k][2]))
    for at in attempts:
        k=at['step']-1
        nxt=next((i for i in range(k,len(b)) if widths[i]==mm),None)
        at['next_close']=None if nxt is None else nxt+1
        at['next_delta']=vec(sequence[min(k+7,len(b)-1)][0]-sequence[k][2])
    return dict(reanchored=retry_steps,fault=fault,independent=oneshot,steps=len(b),sha=sha(src),mm=mm,max_baseline_delta=scalar(err),first_approach_error=scalar(before),
        baseline_target_error=scalar(bounderr),intent_diff=intent_diff,stage=transitions,changes=changes,carry=carried,
        attempts=attempts,blocks=blocks,latency_ms=vec(np.percentile(latencies,[50,95])),peak_step_rad=scalar(max(angles)))
@torch.inference_mode()
def run(station,kind):
    sys.path.insert(0,str(station))
    from grasp import GraspPredictor
    from transfer import RetryPredictor
    cv2.setNumThreads(1);torch.set_num_threads(2)
    p=read(station/'profiles.json')['B3-Drawer-J35-OBS55-P0-E03-15-20261214']
    lock=read(ROOT/'locked.json')
    assert sha(ROOT/'candidate.npz')==lock['weight_sha']
    model=(RetryPredictor if kind=='retry' else GraspPredictor)(p)
    x,y=arrays(station)[-1]
    mat=np.array([[x,-y,0],[y,x,0],[0,0,1]])
    data=[]
    for mm,ids in [(15,['151624','151756','151930','152027']),(12,['153359','153606','153656'])]:
        for name in ids:
            src,=(station.parent/'policy_runs').glob('20261214_'+name+'_*_B3-Drawer-J35-OBS55-P0-E03-'+str(mm)+'-20261214.jsonl')
            a=frun(station,model,src,mm,mat,kind in ('both','retry'),kind!='original')
            data.append(a)
            print(name,a['fault'],a['stage'],a['changes'],a['attempts'],a['latency_ms'],flush=True)
            (ROOT/(kind+'.json')).write_text(json.dumps(data,indent=1)+'\n')
    assert sum(d['steps'] for d in data)==1438
    print('DONE',kind,flush=True)
if __name__=='__main__':
    for kind in sys.argv[2:]:run(Path(sys.argv[1]),kind)
