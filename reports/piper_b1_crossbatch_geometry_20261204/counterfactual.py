"""Fixed-image, fixed-eight-step B1 counterfactual; never connects to a device."""
from functools import lru_cache
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from geometry import data, read


def run(work, geo, trial, out, candidate=None):
    episodes, labels, _, states, _, fk, _ = data(work,geo,trial)
    native=work/'offline_diagnostics/b1_native_roi_imagenet74_20261203'
    sys.path.insert(0,str(native/'code'))
    sys.path.append(str(work/'offline_diagnostics/b1_reduced_proprio74_20261203'))
    from placement_replay import policy
    if candidate is None:
        model,_,digest=policy(native,'original_native74')
        assert digest==read(native/'training_receipt.json')['model_sha256']
    else:
        import hashlib
        from spatial74_policy import build_spatial_policy
        ck=torch.load(candidate,map_location='cpu',weights_only=True)
        model=build_spatial_policy(ck['stats'],ck['config'])
        model.load_state_dict(ck['ema'],strict=True)
        model=model.eval().cuda()
        digest=hashlib.sha256(candidate.read_bytes()).hexdigest()
    torch.set_num_threads(2)
    records=[json.loads(line) for line in (trial/'inputs.jsonl').open()]
    by_stamp={r['stamp']:r for r in records}
    observed=[r for r in records if r['mode_at_query']=='execute']
    logs=list(map(json.loads,trial.with_suffix('.jsonl').open()))
    commands=[r for r in logs if r['event']=='prediction' and r.get('mode')=='execute']
    origin=next(r['mono_ns'] for r in logs if r['event']=='start')
    t=(np.array([r['stamp'] for r in observed])-origin)*1e-9
    assert len(commands)==len(observed)==448
    @lru_cache(128)
    def images(stamp):
        row=by_stamp[stamp]
        im=cv2.imread(str(trial/row['images']['model']))[:,:,::-1]
        return im[:,:288].transpose(2,0,1),im[:128,288:].transpose(2,0,1)
    def plan(i,history):
        buffers=[images(s) for s in observed[i]['history']]
        obs={k:torch.tensor(np.stack(v),device='cuda').float()[None]/255 for k,v in zip(('overhead','wrist'),zip(*buffers))}
        obs['agent_pos']=torch.tensor(np.asarray(history,dtype=np.float32),device='cuda')[None]
        anchor=obs['agent_pos'][:,-1]
        with torch.inference_mode():
            return model.predict_action(obs,a0=anchor,eps=torch.zeros_like(anchor))['action'][0].cpu().numpy()
    i0=observed[0]['history']
    parity=plan(0,[by_stamp[s]['q'] for s in i0])
    if not candidate:
        assert np.allclose(parity[0],commands[0]['ode_raw_target'],atol=1e-7,rtol=0)
    ids={e['id']:e for e in episodes}
    december='20261202_163019_3201875'
    nov='20261123_222344_1410381'
    ref=fk(states[ids[december]['start']+labels[december]['contact_index']])[0]
    matrix=np.array(geo['matrix'])
    wood_offset=(np.r_[246.8163757,344.7821922,1.]-np.r_[labels[december]['uv'],1.]) @ matrix
    lat=np.array([-.033699,.999432]); radial=np.array([lat[1],-lat[0]])
    results={}
    for name,eid,field_open in [('field',None,True),('nov',nov,True),('dec',december,True),('dec_demo_width',december,False)]:
        q0=np.array(observed[0]['q'] if eid is None else states[ids[eid]['start']],dtype=np.float64)
        if field_open:q0[6]=observed[0]['q'][6]
        history=[q0.copy() for _ in range(8)]
        xyz=[]; widths=[]
        for i in range(0,len(observed),8):
            chunk=plan(i,history[-8:])
            for target in chunk:
                q=history[-1].copy()
                q[:6]+=np.clip(target[:6]-q[:6],-np.deg2rad(1.2),np.deg2rad(1.2))
                history.append(q)
                xyz.append(fk(q)[0]);widths.append(float(target[6]))
        xyz=np.array(xyz)
        close=np.flatnonzero(np.array(widths)<=55)
        indices={'first_chunk_end':7,'field_minimum_time':int(np.argmin(abs(t-2.69422))),
                 'lowest_before_3s':int(np.argmin(xyz[t<=3,2]))}
        if len(close):indices['first_predicted_close']=int(close[0])
        results[name]={}
        for k,i in indices.items():
            delta=xyz[i]-ref
            rel=delta[:2]-wood_offset
            results[name][k]=dict(frame=i,t_s=float(t[i]),xyz=xyz[i].tolist(),delta_to_dec_contact_xyz_mm=delta.tolist(),
                                xy_error_mm=float(np.linalg.norm(delta[:2])),width=widths[i],
                                block_relative_radial_lateral_z_mm=[float(rel@radial),float(rel@lat),float(delta[2])])
    return dict(sha256=digest,reference_xyz_mm=ref.tolist(),results=results)


if __name__=='__main__':
    w,g,t,o=map(Path,sys.argv[1:5])
    outcome=run(w,read(g),t,o,Path(sys.argv[5]) if len(sys.argv)>5 else None)
    o.write_text(json.dumps(outcome,indent=2))
