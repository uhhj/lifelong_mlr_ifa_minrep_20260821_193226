"""Feedback-driven rollout through each original test window with actual demonstration timestamps."""
import numpy as np
import cv2,torch
from pathlib import Path
import sys,json,time
from build import KEY,OLD,sha,save,REPORT,read

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from extract import arrays
import struct,hashlib
from unittest.mock import patch
def packet_test(station):
    import pika_usb17 as usb
    from pika17_guard.boundary import width
    link=usb.SerialLink(None)
    link.fd=-1
    frames=[]
    def record(fd,data):
        assert fd==-1
        frames.append(data)
        return len(data)
    with patch.object(link,'open',return_value=None),patch.object(usb.os,'write',side_effect=record):
        for goal in [55,5,55]:link.request(dict(op='move',width_mm=goal))
    assert frames==[usb.POSITION[k]for k in (55,5,55)]
    decoded=[]
    for packet in frames:
        cmd,rad,tail=struct.unpack('<Bf2s',packet)
        assert cmd==0x17 and tail==b'\r\n'
        decoded.append(round(width(rad),5))
    assert all(abs(x-y)<.021 for x,y in zip(decoded,[55,5,55]))
    return decoded
def rows(f):return [json.loads(z) for z in f.read_bytes().splitlines() if z.strip()]
def get(f):
    a=rows(f)
    b=[r for r in a if r.get('sent') and r.get('mode')=='execute']
    d={z['stamp']:z for z in rows(f.with_suffix('')/'inputs.jsonl') if z['mode_at_query']=='execute'}
    return a,b,[d[r['stamp']] for r in b]
def vec(x):return np.round(x,3).tolist()

@torch.inference_mode()
def run(station):
    assert all(sha(station/n)==h for n,h in read(ROOT/"baseline.json")["candidate"].items())
    sys.path.insert(0,str(station))
    from i1_schedule import seq_of,stamp_of
    decoded=packet_test(station)
    from wrist_approach.predictor import WristApproach
    from b3_retry15.grasp import distances,appearance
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
    assert type(obj) is WristApproach
    assert obj.targets.tolist()==obj.post.targets.tolist()==[55,5,5,55]
    assert obj.retry_targets.tolist()==[55,15,15,55]
    assert obj.graph and obj.post.graph
    assert [runner.pika_binary_goal(p,k,31.) for k in (15.,49.99,50.,55.)]==[5,5,55,55]
    assert p['residual_sha256']==sha(station/'b3_retry15'/'candidate.npz')
    print('loaded',torch.cuda.mem_get_info()[0]//1048576,flush=True)
    old=runner.load_policy(runner.PROFILES[OLD])
    assert old.retry_targets.tolist()==old.targets.tolist()==[55,15,15,55]
    assert not old.geometry and not obj.geometry and obj.retry
    assert sha(station/'wrist_approach/wrist.npz')==p['wrist_sha256']
    out=[]
    for m in marks:
        if m['split']!='test':continue
        e=next(z for z in ep if z['reverse_rank']==m['rank'])
        src=station.parent/'recordings'/e['episode_id']/'alignment.jsonl'
        raw=[json.loads(r) for r in src.read_bytes().splitlines() if r.strip()]
        def one(obj):
            record=[]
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
                assert np.isfinite(target).all() and target[6] in [obj.targets[1],55]
                prev=target;ack=times[-1];ready+=1
                if i>=m['release'] and np.argmin(distances(appearance(inp[:,0]),obj.config['centroids']))==0:tally+=1
                record.append([i,*target])
            return np.array(record),modes,retry
        new,modes,retry=one(obj)
        ref,modes0,retry0=one(old)
        assert modes==modes0 and retry==retry0 and np.array_equal(new[:,7],np.where(ref[:,7]==15,5,55))
        assert np.max(abs(new[:,1:7]-ref[:,1:7]))<1e-6
        out.append(dict(rank=m['rank'],windows=len(new),closed=int(sum(new[:,7]==5)),retries=retry,
            max_abs_rad=float(np.max(abs(new[:,1:7]-ref[:,1:7])))))
    assert len(out)==8 and sum(z['windows'] for z in out)==1478
    print('test windows passed',flush=True)
    logs=station.parent/'policy_runs'
    field=[]
    for name in ['190342','190539','190640','190814']:
        path,=logs.glob('20261214_'+name+'_*_'+OLD+'.jsonl')
        a,b,c=get(path)
        assert a[0]['policy']==runner.PROFILES[OLD]
        imgs={}
        def infer(model):
            model.reset_history()
            p=[];tags=[];retry=[];times=[]
            for i,z in enumerate(c):
                pix=[]; pairs=[]
                for frame in z['window']:
                    name=frame['images']['model']
                    if name not in imgs:
                        rgb=cv2.imread(str(path.with_suffix('')/name))[:,:,::-1]
                        imgs[name]=np.stack(np.split(rgb,2,axis=1))
                    pix.append(imgs[name])
                    pairs.append(tuple(frame['cameras'][n] for n in ['external','wrist']))
                assert len(pairs)==8
                t=z['plan']
                query=dict(q=z['q'],mode_at_query='execute',execution=1,previous_sent=b[i-1]['sent'] if i else z['q'],
                    previous_stamp=b[i-1]['stamp'] if i else None,state_rows=t['state_rows'])
                if t.get('real_window_recovery'):query['real_window_recovery']=t['real_window_recovery']
                if i and model is obj and query['previous_sent'][6]==15:
                    query['previous_sent']=query['previous_sent'][:6]+[5]
                start=time.perf_counter_ns()
                p.append(model.predict_window(np.stack(pix),query,list(map(stamp_of,pairs)),list(map(seq_of,pairs))))
                ms=(time.perf_counter_ns()-start)*1e-6
                s=model.trace
                if s['recomputed']:times.append(ms)
                if s['grasp'].get('retry'):retry.append(i+1)
                assert s['ready']
                tags.append([s['policy_stage'],s['jaw_intent'],s['recomputed']])
            return np.array(p),tags,retry,vec(np.percentile(times,[50,95]))
        new,t,retry,ms=infer(obj)
        recorded=np.asarray([z['p'] for z in c])
        baseline,t0,rr,_=infer(old)
        assert np.max(abs(baseline-recorded))<1e-5
        assert t==t0==[[z['plan'][k]for k in ('policy_stage','jaw_intent','recomputed')]for z in c] and retry==rr
        err=float(np.max(abs(new[:,:6]-recorded[:,:6])))
        assert err<1e-5
        goals=[runner.pika_binary_goal(p,x[6],z['measured_at_send'][6]) for x,z in zip(new,b)]
        assert np.array_equal(new[:,6],np.where(recorded[:,6]==15,5,55))
        assert np.array_equal(goals,new[:,6])
        changes=[[i+1,int(x)] for i,x in enumerate(goals) if i==0 or x!=goals[i-1]]
        assert changes==[[i+1,5 if r['pika_17_dispatch']['sent_mm']==15 else 55]for i,r in enumerate(b) if r['pika_write_sent']]
        field.append(dict(archive=name,steps=len(b),goals=changes,retries=retry,max_abs_rad=err,sha=sha(path)))
        print(field[-1],flush=True)
    assert sum(z['steps'] for z in field)==689
    result=dict(profile=KEY,backend='cuda_archive',sha256=p['sha256'],runner_sha256=sha(station/'runner.py'),
        gripper_transport='Pika USB 0x17',intent_target_mm=[55,5,5,55],native_can_offline_verified=True,
        wrist_sha256=p['wrist_sha256'],residual_sha256=p['residual_sha256'],windows=out,field=field,
        retry_reference_mm=15,decoded_mm=decoded,gripper_transition_differences=0)
    if station.name=='b3_visual_contact_5_review_20261214':
        save(station/REPORT,result)
        save(ROOT/'verified.json',result)
    else:
        assert result==read(station/REPORT)==read(ROOT/'verified.json')
        save(ROOT/'installed_gpu.json',result)
    print('PASS',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
