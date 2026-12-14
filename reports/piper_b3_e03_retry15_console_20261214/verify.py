"""Feedback-driven rollout through each original test window with actual demonstration timestamps."""
import numpy as np
import cv2,torch
from pathlib import Path
import sys,json,time
from stage import KEY,OLD,REPORT,PKG,read,sha,save
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from extract_pose import arrays

@torch.inference_mode()
def run(station):
    sys.path.insert(0,str(station))
    from b3_retry15.grasp import distances,appearance
    from b3_retry15.transfer import RetryPredictor
    import runner
    cv2.setNumThreads(1);torch.set_num_threads(2)
    data,marks,axis=arrays(station)
    ep=read(data/'metadata.json')['episodes']
    q,imgs,gap,ids=[np.load(data/(k+'.npy'),mmap_mode='r') for k in ['state','images','gap_after','test']]
    prefix=np.load(data/'prefix.npy',mmap_mode='r')
    p=runner.PROFILES[KEY]
    assert Path(runner.__file__).resolve()==(station/'runner.py').resolve()
    assert runner.uses_i1_pika_usb17(p)
    obj=runner.load_policy(p)
    assert type(obj) is RetryPredictor
    assert obj.targets.tolist()==obj.post.targets.tolist()==[55,15,15,55]
    assert obj.graph and obj.post.graph
    assert [runner.pika_binary_goal(p,k,31.) for k in (15.,49.99,50.,55.)]==[15,15,55,55]
    assert p['residual_sha256']==sha(station/PKG/'candidate.npz')
    print('loaded',torch.cuda.mem_get_info()[0]//1048576,flush=True)
    out=[]
    for m in marks:
        if m['split']!='test':continue
        e=next(z for z in ep if z['reverse_rank']==m['rank'])
        src=station.parent/'recordings'/e['episode_id']/'alignment.jsonl'
        raw=[json.loads(r) for r in src.read_bytes().splitlines() if r.strip()]
        obj.reset_history()
        prev=None;ack=None;tally=0;retry=[];modes=[];ready=0
        indices=ids[(ids>=m['start'])&(ids<m['stop'])]
        if read(data/'startup.json')[e['row']]['status']=='eligible':indices=np.r_[m['start'],indices]
        for v in indices:
            i=int(v)
            offset=e['source_rows_inclusive'][0]+i-e['start']
            w=raw[offset-7:offset+1]
            times=[r['sample_monotonic_ns'] for r in w]
            seq=[tuple(r['cameras'][k]['sequence'] for k in ('overhead','wrist')) for r in w]
            base=i-7
            lo=max(m['start'],base)
            state=q[lo:i+1].copy()
            im=imgs[lo:i+1].copy()
            if len(im)<8:
                im=np.concatenate([prefix[e['row'],-(8-len(im)):],im])
                state=np.concatenate([np.repeat(state[:1],8-len(state),axis=0),state])
            inp=im.transpose(0,1,3,4,2)
            query=dict(mode_at_query='execute',execution=1,q=state[-1].tolist(),previous_sent=state[-1].tolist() if prev is None else prev,
                previous_stamp=ack,state_rows=state.tolist())
            target=obj.predict_window(inp,query,times,seq)
            t=obj.trace
            if t['grasp'].get('retry'):retry.append([i-e['start'],m['release']-e['start']])
            if not modes or modes[-1][1]!=t['policy_stage']:modes.append([i-e['start'],t['policy_stage']])
            assert np.isfinite(target).all() and target[6] in [15,55]
            prev=target;ack=times[-1];ready+=1
            if i>=m['release'] and np.argmin(distances(appearance(inp[:,0]),obj.config['centroids']))==0:tally+=1
        out.append(dict(rank=m['rank'],count=ready,retries=retry,stages=modes,late_closed_class=tally))
        print(out[-1],flush=True)
    assert len(out)==8 and sum(z['count'] for z in out)==1478
    assert out==read(ROOT.parent/'test_final.json') and not any(x['retries'] for x in out)
    ref=read(ROOT.parent/'retry.json')
    x,y=axis
    mat=np.array([[x,-y,0],[y,x,0],[0,0,1]])
    checks=[]
    for j,(mm,name) in enumerate([(15,'151624'),(15,'151756'),(15,'151930'),(15,'152027'),(12,'153359'),(12,'153606'),(12,'153656')]):
        src,=(station.parent/'policy_runs').glob('20261214_'+name+'_*_B3-Drawer-J35-OBS55-P0-E03-'+str(mm)+'-20261214.jsonl')
        # Keep the archived input opening, always produce 15/55 in this release.
        a=frun15(station,obj,src,mm,mat,True,True)
        assert a['sha']==ref[j]['sha'] and a['fault'] is None
        assert a['baseline_target_error']==a['first_approach_error']==0
        if mm==15:
            for key in ['stage','changes','reanchored','carry','attempts','blocks']:
                assert a[key]==ref[j][key],(key,j)
        assert all(z[1] in (15,55) for z in a['changes'])
        checks.append({k:a[k] for k in ('steps','sha','mm','stage','changes','fault','first_approach_error','baseline_target_error','reanchored','attempts','carry','latency_ms')})
        print(j+1,a['steps'],a['changes'],flush=True)
    assert sum(z['steps'] for z in checks)==1438
    assert checks[2]['changes']==[[1,55],[66,15],[113,55],[170,15],[237,55]]
    assert checks[2]['attempts'][0]['step']==129
    report=dict(profile=KEY,sha256=p['sha256'],residual_sha256=p['residual_sha256'],
        windows=[dict(w,windows=w['count']) for w in out],field=checks,native_can_offline_verified=True,
        runner_sha256=sha(station/'runner.py'),gripper_transport='Pika USB 0x17',intent_target_mm=[55,15,15,55])
    save(station/REPORT,report)
    save(ROOT/'verified.json',report)
    print('offline PASS',flush=True)

def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
def vec(x):return np.round(x,3).tolist()
def scalar(x):return round(float(x),4)
def frun15(station,model,src,mm,mat,retry,geo):
    from i1_schedule import seq_of,stamp_of
    from i1_eef_ik import fk
    from i1_native_can import bounded_i1_target
    from bus import TargetGuardFault
    def xyz(row):return fk(np.asarray(row)[:6])[0]@mat
    assert model.geometry and geo and model.retry and retry
    assert model.targets.tolist()==model.post.targets.tolist()==[55,15,15,55]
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
        assert goal==(15 if s['jaw_intent'] in ('CLOSE','HOLD') else 55)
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
        nxt=next((i for i in range(k,len(b)) if widths[i]==15),None)
        at['next_close']=None if nxt is None else nxt+1
        at['next_delta']=vec(sequence[min(k+7,len(b)-1)][0]-sequence[k][2])
    return dict(reanchored=retry_steps,fault=fault,independent=oneshot,steps=len(b),sha=sha(src),mm=mm,max_baseline_delta=scalar(err),first_approach_error=scalar(before),
        baseline_target_error=scalar(bounderr),intent_diff=intent_diff,stage=transitions,changes=changes,carry=carried,
        attempts=attempts,blocks=blocks,latency_ms=vec(np.percentile(latencies,[50,95])),peak_step_rad=scalar(max(angles)))

if __name__=='__main__':run(Path(sys.argv[1]))
