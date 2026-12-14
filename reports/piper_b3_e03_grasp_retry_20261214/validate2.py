"""Feedback-driven rollout through each original test window with actual demonstration timestamps."""
import numpy as np
import cv2,torch
from pathlib import Path
import sys,json,time
from extract_pose import arrays,ROOT,read,sha

@torch.inference_mode()
def run(station):
    sys.path.insert(0,str(station))
    from grasp import route,distances,appearance
    from transfer import RetryPredictor as GraspPredictor
    cv2.setNumThreads(1);torch.set_num_threads(2)
    data,marks,axis=arrays(station)
    ep=read(data/'metadata.json')['episodes']
    q,imgs,gap,ids=[np.load(data/(k+'.npy'),mmap_mode='r') for k in ['state','images','gap_after','test']]
    prefix=np.load(data/'prefix.npy',mmap_mode='r')
    p=read(station/'profiles.json')['B3-Drawer-J35-OBS55-P0-E03-15-20261214']
    obj=GraspPredictor(p)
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
    (ROOT/'test_final.json').write_text(json.dumps(out))
    print('DONE')
if __name__=='__main__':run(Path(sys.argv[1]))
