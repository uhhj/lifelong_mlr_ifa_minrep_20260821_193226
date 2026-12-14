"""Check the new target mapping and full solver on the four 30/55 recordings."""
from prepare import BASE,KEY,read,save,sha,Path,sys
import cv2,torch
import numpy as np

def rows(p):return [json.loads(line) for line in p.read_bytes().splitlines() if line.strip()]
import json

@torch.inference_mode()
def replay(station,out):
    sys.path.insert(0,str(station))
    from runner import PROFILES,load_policy,pika_binary_goal,uses_i1_pika_usb17
    from pika_usb17 import POSITION
    from i1_schedule import seq_of,stamp_of
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    p=PROFILES[KEY]
    assert p==dict(PROFILES[BASE],version=p['version'],gripper_close_mm=15)
    assert uses_i1_pika_usb17(p) and POSITION[15][0]==POSITION[55][0]==0x17
    obj=load_policy(p)
    assert obj.targets.tolist()==obj.post.targets.tolist()==[55,15,15,55]
    runs=sorted(f for f in (station.parent/'policy_runs').glob('20261214_*_'+BASE+'.jsonl')
                if '20261214_143255'<=f.name[:15]<='20261214_143701')
    assert len(runs)==4
    result=[]
    for f in runs:
        root=f.with_suffix('')
        ev=rows(f)
        assert ev[0]['policy']==PROFILES[BASE]
        sent=[r for r in ev if r.get('mode')=='execute' and r.get('sent')]
        arc={r['stamp']:r for r in rows(root/'inputs.jsonl') if r['mode_at_query']=='execute'}
        prev,stamp=sent[0]['q'],None
        obj.reset_history()
        images={}
        command=[]
        recoveries=0
        err=0.
        for i,r in enumerate(sent):
            z=arc[r['stamp']]
            pix=[];pairs=[]
            for frame in z['window']:
                img=frame['images']['model']
                if img not in images:
                    rgb=cv2.imread(str(root/img))[:,:,::-1]
                    images[img]=np.stack(np.split(rgb,2,axis=1))
                pix.append(images[img])
                pairs.append(tuple(frame['cameras'][n] for n in ['external','wrist']))
            plan=z['plan']
            query=dict(q=z['q'],mode_at_query='execute',execution=1,previous_sent=prev,
                       previous_stamp=stamp,state_rows=plan['state_rows'])
            if plan.get('real_window_recovery'):
                query['real_window_recovery']=plan['real_window_recovery']
                recoveries+=1
            pred=obj.predict_window(np.stack(pix),query,list(map(stamp_of,pairs)),list(map(seq_of,pairs)))
            for name in ['offset','recomputed','policy_stage','jaw_intent','jaw_plan','prior_steps','prior_close_features']:
                assert obj.trace[name]==plan[name],(i,name)
            delta=float(np.max(np.abs(np.array(pred[:6])-z['p'][:6])))
            err=max(err,delta)
            assert delta<1.e-5,(i,delta)
            target=pika_binary_goal(p,pred[6],r['measured_at_send'][6])
            assert target==pred[6]==(15 if r['pika_target_mm']==30 else 55)
            assert r['pika_target_mm'] in [30,55]
            command.append(target)
            prev,stamp=list(r['sent'][:6])+[target],z['stamp']
        changes=[[i+1,t] for i,t in enumerate(command) if not i or command[i-1]!=t]
        result.append(dict(log_sha=sha(f),steps=len(sent),closed=command.count(15),opened=command.count(55),
             changes=changes,max_arm_rad=err,recovery=recoveries,identical_intents=True))
        print(result[-1],flush=True)
    assert sum(x['steps'] for x in result)==596
    save(out/'recent.json',result)
if __name__=='__main__':replay(*map(Path,sys.argv[1:3]))
