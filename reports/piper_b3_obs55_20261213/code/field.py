"""Replay five OBS35 trials at their recorded inputs and compare decoded outputs, without hardware."""
import sys,json
from pathlib import Path
import numpy as np
import cv2
import torch
from prepare import KEY,read

def run(station):
    sys.path.insert(0,str(station))
    import runner
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    live=runner.load_policy(runner.PROFILES[KEY])
    root=station.parent/'policy_runs'
    files=sorted(f for f in root.glob('20261213_*_'+KEY+'.jsonl') if '221755'<=f.name[9:15]<='222457')
    assert len(files)==5
    results=[]
    for no,f in enumerate(files,1):
        directory=f.with_suffix('')
        samples=[r for r in map(json.loads,f.read_bytes().splitlines()) if r.get('mode')=='execute' and r.get('sent')]
        inputs={r['stamp']:r for r in map(json.loads,(directory/'inputs.jsonl').read_bytes().splitlines()) if r['mode_at_query']=='execute'}
        live.reset_history()
        prev=samples[0]['q']
        ack=None
        count=closed=late=replans=0
        worst=0.
        for i,r in enumerate(samples):
            e=inputs[r['stamp']]
            plan=e['plan']
            w=e['window']
            times=[x['stamp'] for x in w]
            seq=[tuple(x['cameras'][c]['sequence'] for c in ('external','wrist')) for x in w]
            query=dict(mode_at_query='execute',execution=1,q=r['q'],previous_sent=prev,previous_stamp=ack,state_rows=plan['state_rows'])
            images=np.stack([np.stack(np.split(cv2.imread(str(directory/x['images']['model']))[:,:,::-1],2,axis=1)) for x in w])
            result=live.predict_window(images,query,times,seq)
            z=live.trace
            assert all(plan[k]==z[k] for k in ['jaw_intent','policy_stage','offset','recomputed','prior_steps','prior_close_features']), (no,i,plan['jaw_intent'],z['jaw_intent'])
            diff=np.abs(np.array(result[:6])-e['p'][:6]).max()
            worst=max(worst,float(diff))
            assert diff<1e-5,(no,i,diff)
            assert result[6]==(55 if r['pika_target_mm']==70 else 30)
            prev,ack=result,times[-1]
            closed+=int(result[6]==30)
            count+=int(result[6]==55)
            late+=int(z['policy_stage']=='post')
            replans+=int(z['recomputed'])
        results.append(dict(run=no,steps=len(samples),opened=count,closed=closed,post=late,replans=replans,max_arm_delta_rad=worst))
    return results

if __name__=='__main__':
    result=run(Path(sys.argv[1]))
    (Path(sys.argv[2])/'field.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
