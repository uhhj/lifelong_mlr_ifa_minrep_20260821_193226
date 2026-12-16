"""Replay the selected tasks using the debug-free production path and recorded inputs only."""
from pathlib import Path
import sys, gc, json
import torch, cv2
import numpy as np
from prepare_choices import NEW,key,sha,read,save,HERE
panel=Path(sys.argv[1]).resolve()
prior=Path(sys.argv[2]).resolve()
sys.path.insert(0,str(prior))
sys.path.insert(0,str(panel))
import runner
from audit import trial,inputs

def main():
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.55)
    assert runner.HERE==panel
    scores={}
    for task,epoch in NEW:
        k=key(task,epoch)
        profile=runner.PROFILES[k]
        model=runner.load_policy(profile)
        src=prior/f'private_{epoch:03d}.npz'
        meta=read(prior/f'check_{epoch:03d}.json')
        assert sha(src)==meta['output_sha256'] and meta['weights_sha256']==profile['sha256']
        target=np.load(src)
        goals=np.split(target['y'],np.cumsum(target['spans'])[:-1])
        err=[]
        trials=0
        cmds=[]
        for i in range(1,14):
            r,x,q,p,s,m,f=trial(i)
            if r[0]['policy']['task']!=task:
                continue
            trials+=1
            h=inputs(f)
            cache={}
            def image(item):
                name=item['images']['model']
                if name not in cache:
                    u=cv2.imread(str(f.with_suffix('')/name))
                    cache[name]=np.stack(np.split(cv2.cvtColor(u,cv2.COLOR_BGR2RGB),2,axis=1))
                return cache[name]
            for j,event in enumerate(x):
                row=h[event['stamp']]
                data=np.stack([image(v) for v in row['window']])
                seq=[tuple(v['cameras'][c]['sequence'] for c in ('external','wrist')) for v in row['window']]
                query=dict(state_rows=row['plan']['state_rows'],q=row['q'],mode_at_query='preview',execution=0)
                y=model.predict_window(data,query,row['history'],seq)
                assert model.trace['ready'] and not model.trace['missing_state_indices']
                assert model.trace['task']==task and np.isfinite(y).all()
                err.append(np.max(np.abs(goals[i-1][j]-y)))
                value=runner.pika_binary_goal(profile,y[-1],q[j,6])
                assert value==profile['gripper_close_mm' if goals[i-1][j,-1]<50 else 'gripper_open_mm']
                cmds.append(value)
        scores[k]=dict(trials=trials,windows=len(err),max_abs=float(max(err)),same=sum(float(e)==0 for e in err),
                       sha256=profile['sha256'],binary_differences=0,targets=sorted(set(cmds)))
        save(HERE/'field.json',scores)
        print(k,scores[k],flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
if __name__=='__main__':
    main()
