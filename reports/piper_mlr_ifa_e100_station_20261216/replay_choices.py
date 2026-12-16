"""Replay the staged policy on validation windows. Never open CAN, camera or serial devices."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from prepare_choices import TASKS, NEW, SHA, CFG, sha, key as key_for

here=Path(__file__).resolve().parent
console=Path(sys.argv[1]).resolve()
reference=Path(sys.argv[2]).resolve()
dest=Path(sys.argv[3]).resolve()
sys.path.insert(0,str(console))

import runner
from pika_usb17 import POSITION
from i1_schedule import latest_window


def read(path):
    return json.loads(path.read_bytes())


def save(path,record):
    data=json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    path.write_text(data)


def main():
    assert runner.HERE==console
    torch.cuda.set_per_process_memory_fraction(.65)
    meta=read(reference/'inventory.json')
    done=read(reference/'completed.json')
    assert meta['cfg_sha256']==CFG
    assert sha(reference/'reference.npz')==meta['reference_sha256']
    ref=dict(np.load(reference/'reference.npz',allow_pickle=False))
    assert len(ref['a'])==4392
    previous=read(reference/'scores.json')['metrics']
    assert runner.I1_PIKA_MIDPOINT_MM==50
    results={}
    for task,epoch in NEW:
        idx,closed,opened=TASKS[task]
        key=key_for(task,epoch)
        offset=sum(e['count'] for e in meta['episodes'] if e['task'] in list(TASKS)[:idx])
        path=reference/f'val_{epoch:03d}.npz'
        assert sha(path)==done['prediction_files'][path.name]
        old=dict(np.load(path,allow_pickle=False))
        assert np.array_equal(old['mask'],ref['mask'])
        assert meta['checkpoints'][f'ep{epoch-1:03d}.pt']==SHA[epoch]
        profile=runner.PROFILES[key]
        assert profile['task']==task and profile['task_index']==idx and profile['sha256']==SHA[epoch]
        assert runner.uses_i1_pika_usb17(profile) and profile['family']=='MLR+IFA'
        assert not runner.uses_fixed_grip(key,profile)
        assert not profile.get('gripper_close_below_feedback')
        probe=[runner.pika_binary_goal(profile,x,20.) for x in [49.999,50.,50.001]]
        assert probe==[closed,opened,opened]
        assert all(POSITION[mm][0]==0x17 for mm in probe)
        print('loading',task,flush=True)
        net=runner.load_policy(profile)
        from inputs import CACHE, ROOT, NAMES
        assert ROOT==runner.WORK/'offline_training/mlr_ifa_b1_i1_drawer_20261214'
        assert NAMES[idx]==task
        folder=CACHE[idx]
        cache=read(folder/'metadata.json')
        assert cache['camera_order']==['overhead','wrist']
        windows=np.load(ROOT/'windows.npz',allow_pickle=False)
        seq=windows[task+'_val']
        assert hashlib.sha256(seq.astype('<i8').tobytes()).hexdigest()==meta['split'][task]['windows_sha']
        count=len(seq)
        load=lambda k:np.load(folder/(k+'.npy'),mmap_mode='r')
        frames=load('images')
        prefix=load('prefix').reshape(-1,2,3,144,192)
        states=np.vstack((load('state'),windows[task+'_extra']))
        assert np.array_equal(states[seq[:,-1]],ref['q'][offset:offset+count])
        assert read(ROOT/'run_config.json')['input']['commands'][idx]==profile['instruction']
        target=ref['q'][offset:offset+count].astype(float)+ref['units'].astype(float)*old['point'][offset:offset+count].astype(float)
        actual=[]; delay=[]; examples=[]; choices=[]; match=[]; stamps=[i*33333333 for i in range(1,9)]
        sequences=[(i+1,i+501) for i in range(8)]
        groups=[[dict(sequence=a[c],host_monotonic_ns=b+c*2000000) for a,b in zip(sequences,stamps)] for c in (0,1)]
        assert len(latest_window(groups,(0,0)))==8
        for i,w in enumerate(seq):
            raw=np.stack([frames[k] if k<len(frames) else prefix[k-len(frames)] for k in w])
            assert raw.shape==(8,2,3,144,192) and raw.dtype==np.uint8
            rgb=raw.transpose(0,1,3,4,2).copy()
            q=states[w].tolist()
            query=dict(q=q[-1],state_rows=q,mode_at_query='preview',execution=0)
            if i==0:
                test=np.zeros((480,640,3),np.uint8)
                test[:]=[10,50,90]
                assert np.array_equal(net.prepare_views([test,255-test])[:,0,0],[[90,50,10],[165,205,245]])
                out=net.predict_window(rgb[-3:],dict(query,state_rows=q[-3:]),stamps[-3:],sequences[-3:])
                assert len(net.history)==3 and out==q[-1] and not net.trace['ready']
            start=time.perf_counter()
            result=net.predict_window(rgb,query,stamps,sequences)
            delay.append((time.perf_counter()-start)*1000.)
            assert len(net.history)==8 and net.trace['ready'] and not net.trace['missing_state_indices']
            assert net.trace['task']==task and np.isfinite(result).all()
            assert np.array_equal(net.trace['state_rows'],states[w])
            actual.append(result)
            choices.append(runner.pika_binary_goal(profile,result[-1],q[-1][-1]))
            match.append(net.trace['component']==int(np.argmax(old['logits'][offset+i])))
            if i in (0,count//2,count-1):
                examples.append(dict(row=i,task=task,epoch=epoch,window_size=8,component=net.trace['component'],
                    dispatch_mm=choices[-1],reference_same_component=bool(match[-1])))
            if (i+1)%500==0:
                print('replayed',task,i+1,flush=True)
        pred=np.asarray(actual)
        delta=pred-target
        cmd=ref['a'][offset:offset+count].astype(float)
        arm_delta=np.abs(np.rad2deg(delta[:,:6]))
        arm_mae=float(np.abs(np.rad2deg(pred[:,:6]-cmd[:,:6])).mean())
        grip_delta=np.abs(delta[:,6])
        binary=np.where(target[:,6]<50.,closed,opened)
        stats=dict(profile=key,sha256=SHA[epoch],task_id=idx,instruction=profile['instruction'],windows=examples,
            source_sha256=sha(console/'mlr_ifa_policy.py'),runner_sha256=sha(console/'runner.py'),
            inputs=count,episodes=meta['split'][task]['episodes'],endpoint_equal=True,
            unit_test_mm=probe,threshold_mm=50,closed_mm=closed,opened_mm=opened,
            differing_components=np.flatnonzero(~np.asarray(match)).tolist(),
            differing_binary=np.flatnonzero(binary!=choices).tolist(),
            component_differences=int(count-sum(match)),binary_differences=int(np.count_nonzero(binary!=choices)),
            close_predictions=int(choices.count(closed)),open_predictions=int(choices.count(opened)),
            max_axis_delta_deg=float(arm_delta.max()),mean_axis_delta_deg=float(arm_delta.mean()),
            max_width_delta_mm=float(grip_delta.max()),mean_width_delta_mm=float(grip_delta.mean()),
            arm_mae_deg=arm_mae,reference_arm_mae_deg=previous[str(epoch)][task]['mae'],
            latency_ms_p50_p95=[float(x) for x in np.percentile(delay[10:],[50,95])])
        print(json.dumps(stats),flush=True)
        save(dest/('checked-'+key+'.json'),stats)
        results[key]=stats
        del net
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    total=sum(s['inputs'] for s in results.values())
    assert total==4392
    save(dest/'replay.json',dict(tasks=results,total=total,peak_mib=round(torch.cuda.max_memory_reserved()/2**20)))


if __name__=='__main__':
    main()
