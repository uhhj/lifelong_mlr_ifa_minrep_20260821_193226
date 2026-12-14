"""Frozen-input diagnostic. No runner, bus, camera or actuator is instantiated."""
import sys,json
from pathlib import Path
import numpy as np
import cv2,torch

def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(v) for v in p.read_bytes().splitlines() if v.strip()]

@torch.inference_mode()
def compare(logs,station,axis):
    sys.path.insert(0,str(station))
    from b3_state5_policy import DrawerPredictor
    from i1_eef_ik import fk
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    key='B3-Drawer-J35-OBS35-20261213'
    files=sorted(p for p in logs.glob('*_'+key+'.jsonl') if '20261213_230114'<=p.name[:15]<='20261214_131912')
    profile=read(station/'profiles.json')[key]
    model=DrawerPredictor(profile,device='cuda')
    out=[]
    for idx,f in enumerate(files,1):
        if idx==5:continue
        where=f.with_suffix('')
        ev=rows(f)
        assert ev[0]['policy']==profile
        s=[r for r in ev if r.get('sent') and r.get('mode')=='execute']
        inp={r['stamp']:r for r in rows(where/'inputs.jsonl') if r['mode_at_query']=='execute'}
        c=next(i for i,r in enumerate(s) if r['pika_target_mm']==30)
        h=next(i for i in range(c,len(s)) if s[i]['q'][6]<=32)
        past=[]
        blocks=[]
        maxerr=0.
        for i,r in enumerate(s):
            e=inp[r['stamp']]
            plan=e['plan']
            if i>=h and plan['recomputed'] and ((idx!=3 and plan['policy_stage']=='post') or (idx==3 and i==0)):
                branch=model if idx==3 else model.post
                assert plan['offset']==0
                q=np.array(r['q'],float)
                images=np.stack([np.stack(np.split(cv2.imread(str(where/x['images']['model']))[:,:,::-1],2,axis=1))
                                  for x in e['window']]).transpose(0,1,4,2,3)[None].copy()
                results={}
                for value in ([None,30.,55.] if idx==3 else [None,18.,13.7]):
                    branch.rows=np.asarray(plan['state_rows'],np.float32)
                    if value!=None:branch.rows[-1,6]=value
                    branch.close_history.clear()
                    branch.close_history.extend(past)
                    pred=branch._rollout(images,q,q)
                    if idx!=3:np.testing.assert_allclose(branch.block_prior,plan['prior_close_features'],atol=1.e-6)
                    if value is None:
                        assert branch.intents==plan['jaw_plan'],(idx,i,branch.intents,plan['jaw_plan'])
                        err=float(np.max(np.abs(pred[0,:6]-e['p'][:6])))
                        maxerr=max(maxerr,err)
                        assert err<1e-5,(idx,i,err)
                    disp=fk(pred[-1,:6])[0]-fk(q[:6])[0]
                    results['recorded' if value is None else str(value)]=[round(float(disp@axis),3),int(sum(pred[:,6]==30)),branch.intents[0]]
                complete=bool(i+7<len(s) and s[i+7]['i1_plan']['offset']==7 and s[i+7]['i1_plan']['chunk_stamp']==s[i]['i1_plan']['chunk_stamp'])
                blocks.append(dict(step=i+1,fully_sent=complete,mm=round(q[6],2),query=results))
            past.append(r['pika_target_mm']==30)
        out.append(dict(trial=idx,blocks=blocks,max_error_rad=maxerr))
    return out

if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2]),np.array(json.loads(sys.argv[3])))))
