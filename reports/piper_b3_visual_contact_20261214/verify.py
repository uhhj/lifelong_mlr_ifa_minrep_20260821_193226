"""Feedback-driven rollout through each original test window with actual demonstration timestamps."""
import numpy as np
import cv2,torch
from pathlib import Path
import sys,json,time
from build import KEY,OLD,stage_path,sha,save

ROOT=Path(__file__).resolve().parent
from extract import arrays,read

@torch.inference_mode()
def run(station):
    station=stage_path(station)
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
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
    assert obj.targets.tolist()==obj.post.targets.tolist()==[55,15,15,55]
    assert obj.graph and obj.post.graph
    assert [runner.pika_binary_goal(p,k,31.) for k in (15.,49.99,50.,55.)]==[15,15,55,55]
    assert p['residual_sha256']==sha(station/'b3_retry15'/'candidate.npz')
    print('loaded',torch.cuda.mem_get_info()[0]//1048576,flush=True)
    fit=obj.wrist_fit
    assert sha(station/'wrist_approach/wrist.npz')==p['wrist_sha256']
    for n,h in read(ROOT/'stage_manifest.json')['old'].items():assert sha(station.parent/'piper_test_console_pika_b1_full_v1'/n)==h
    out=[]
    for m in marks:
        if m['split']!='test':continue
        e=next(z for z in ep if z['reverse_rank']==m['rank'])
        src=station.parent/'recordings'/e['episode_id']/'alignment.jsonl'
        raw=[json.loads(r) for r in src.read_bytes().splitlines() if r.strip()]
        def one(visual):
            obj.wrist_fit=fit if visual else None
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
                assert np.isfinite(target).all() and target[6] in [15,55]
                prev=target;ack=times[-1];ready+=1
                if i>=m['release'] and np.argmin(distances(appearance(inp[:,0]),obj.config['centroids']))==0:tally+=1
                record.append([i,*target])
            return np.array(record),modes,retry
        new,modes,retry=one(True)
        ref,modes0,retry0=one(False)
        assert modes==modes0 and retry==retry0 and np.array_equal(new[:,7],ref[:,7])
        ix=new[:,0].astype(int)
        ok=(ix>=m['start'])&(ix<m['close'])&~gap[ix].astype(bool)
        def errors(raw):
            distance=np.linalg.norm(fk(raw[ok,1:7])[0]-fk(q[ix[ok]+1,:6].astype(float))[0],axis=1)
            near=ix[ok]>=m['close']-16
            return [round(float(x.mean()),4) for x in [distance,distance[near],distance[~near]]]
        out.append(dict(rank=m['rank'],count=len(new),jaw_differences=0,retries=retry,stages=modes,
            first_close_vs_label=int(ix[np.flatnonzero(new[:,7]==15)[0]]-m['close']),
            ref=errors(ref),wrist=errors(new)))
        print(out[-1],flush=True)
    assert len(out)==8 and sum(z['count'] for z in out)==1478
    assert not any(x['retries'] for x in out)
    save(ROOT/'scheduled.json',out)
if __name__=='__main__':run(Path(sys.argv[1]))
