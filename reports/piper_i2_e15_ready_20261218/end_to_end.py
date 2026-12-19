"""Eight archived logs, unmodified E15 six-axis reference, identical binary USB logic, no I/O to hardware."""
from mock_run import *
import importlib.util
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def summary(values):
    q=np.percentile(values,[50,90,95,99,100])
    return dict(n=len(values),p50=float(q[0]),p90=float(q[1]),p95=float(q[2]),p99=float(q[3]),maximum=float(q[4]),
                over_33ms=int(np.sum(np.asarray(values)>1000./30.)))
def test(station,name,paths,partial=False):
    cv2.setNumThreads(1)
    a4=D.parent/'i2_e15_A4_20261218'
    source=D.parent/'i2_e15_A123_20261218'
    meta=read(a4/'field_index.json')['logs']
    p=configuration(name)
    key='I2-MLR-IFA-E15-'+name+'-offline'
    assert runner.uses_i1_pika_usb17(p) and not runner.uses_fixed_grip(key,p)
    assert p['duration']==30 and p['gripper_close_mm']==5 and p['gripper_open_mm']==55 and p['field_m6']['cube_mm']==30
    assert not outside_start([0.]*7,p)
    goal_test=dispatch_test(p,None)
    packet=packet_test(s)
    profile_hash=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    print('loading',name,flush=True)
    t0=time.perf_counter()
    model=I2Ready(p)
    elapsed=time.perf_counter()-t0
    print('loaded',elapsed,flush=True)
    reference=D/('private_'+name+'.npz')
    assert sha(reference)==read(D/('regression_'+name+'.json'))['paths']
    expected=np.load(reference)
    metrics=[];times=[]
    for i,path in enumerate(paths):
        meta_i=meta[i]
        assert sha(path)==meta_i['log']and sha(path.with_suffix('')/'inputs.jsonl')==meta_i['inputs']
        a,get=loadcase(path)
        n=len(a)
        assert n==meta_i['length']
        file=source/f'field_{i}.pt'
        assert sha(file)==meta_i['private_hash']
        db=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
        arm=db['arm'].numpy()
        assert digest(arm)==meta_i['arm_sha']
        reps=expected['causal'+str(i)]
        lengths=[];out=[];out_g=[];routed=[];last=None;res=[];state_diff=0.;z_diff=0.
        model.reset_history()
        for j in range(n):
            args=get(j,2000+i)
            assert len(args[2])==8 and args[2][-1]==a[j]['stamp']
            start=time.perf_counter_ns()
            y=model.predict_window(*args)
            dt=(time.perf_counter_ns()-start)/1e6
            lengths.append(dt);out.append(y[:6]);out_g.append(y[6])
            tr=model.trace
            assert tr['ready'] and tr['recomputed'] and tr['history']==8 and tr['chunk_stamp']==a[j]['stamp']
            binary=runner.pika_binary_goal(p,y[6],a[j]['q'][6])
            sent=split_goal(binary,last,tr['m6_stage'],p['field_m6']['cube_mm'])
            routed.append(sent)
            if sent!=last:res.append([j,int(sent)])
            last=sent
            if j%31==0 or y[6]!=reps[j]:
                state_diff=max(state_diff,float((model.features[0,1536:-1].cpu()-db['stage'][0,j]).abs().max()))
                z_diff=max(z_diff,float((model.core.latent[0].cpu()-db['x'][0,j,:512]).abs().max()))
        times.extend(lengths)
        out=np.asarray(out);matched=digest(out)==meta_i['arm_sha']
        differences=np.flatnonzero(np.array(out_g)!=reps)
        info=dict(index=i,n=n,arm_unchanged=matched,arm_hash=digest(out),max_rad=float(abs(out-arm).max()),
                  mismatches=int(len(differences)),first_differences=differences[:8].tolist(),
                  mapped_mismatch=int((np.array(routed)!=out_g).sum()),transitions=len(res)-1,
                  stage_max=state_diff,latent_max=z_diff,latency_ms=summary(lengths),intents=digest(np.array(routed,dtype='<i8')))
        metrics.append(info)
        print(i,n,matched,info['mismatches'],info['mapped_mismatch'],round(info['latency_ms']['p95'],2),
            state_diff,z_diff,info['first_differences'],flush=True)
        if partial and i>=0:break
    core=dict(name=name,step=p['jaw_step']['sha256'],profile_hash=profile_hash,epoch=15,duration=p['duration'],
            source=sha(Path(__file__)),predictor=sha(D/'ready_predictor.py'),verification=sha(D/'mock_run.py'),
            packet=packet,goals=goal_test,loading_s=elapsed,measurements=metrics,latency_ms=summary(times),
            peak_mib=int(torch.cuda.max_memory_allocated()/2**20),hardware_access=False)
    save(('probe_live_'if partial else 'endtoend_')+name,core)
    assert all(t['arm_unchanged']and not t['mismatches']and not t['mapped_mismatch'] for t in metrics)
    if not partial:assert len(paths)==8 and len(times)==3913
    print('done',flush=True)
if __name__=='__main__':test(s,sys.argv[2],list(map(Path,sys.argv[4:])),sys.argv[3]=='short')
