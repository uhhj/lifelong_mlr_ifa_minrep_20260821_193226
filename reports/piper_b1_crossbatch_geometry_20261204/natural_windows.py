"""Eight-step predictions at actual Dec 2 close windows, using synchronized archived views."""
from decimal import Decimal
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np
import torch
from geometry import data, read


def evaluate(work,geo,trial,out,checkpoint=None):
    _,_,_,_,_,fk,_=data(work,geo,trial)
    native=work/'offline_diagnostics/b1_native_roi_imagenet74_20261203'
    sys.path[:0]=[str(native),str(native/'code'),str(work/'offline_diagnostics/b1_reduced_proprio74_20261203')]
    from native_view import overhead_chw
    from spatial74_policy import build_spatial_policy
    cp=checkpoint if checkpoint else native/'run/epoch_50.pt'
    ck=torch.load(cp,map_location='cpu',weights_only=True)
    model=build_spatial_policy(ck['stats'],ck['config']);model.load_state_dict(ck['ema'],strict=True)
    model=model.eval().cuda(); del ck
    root=work/'recordings'
    training={r['id'] for r in read(native/'ode_cache/metadata.json')['episodes']}
    held=[p for p in sorted(root.glob('20261202_*')) if p.name not in training and
          (p/'episode_summary.json').exists() and read(p/'episode_summary.json')['outcome']=='success']
    selected=held+[root/'20261202_163019_3201875']
    results=[]
    for p in selected:
        rows=list(map(json.loads,(p/'alignment.jsonl').open()))
        assert all(r['feedback'] is not None and r['target'] is not None for r in rows)
        def vector(name):
            return np.array([r[name]['joints_rad']+[r[name]['gripper_mm']] for r in rows],np.float32)
        q=vector('feedback');cmd=vector('target')
        crosses=np.flatnonzero((cmd[:-1,6]>55)&(cmd[1:,6]<=55))+1
        assert len(crosses)>0
        j=int(crosses[0]);stamp=np.array([r['sample_monotonic_ns'] for r in rows])
        prefix=p/'episode0/camera/color'
        files=sorted((prefix/'overhead').glob('*.jpg'),key=lambda f:Decimal(f.stem))
        assert len(files)==len(q) and max(abs(int(Decimal(f.stem)*10**9)-int(t)) for f,t in zip(files,stamp))<=502
        def predict(ix,width=None):
            assert ix>=0
            hist=np.maximum(0,np.arange(ix-7,ix+1))
            head=[];wrist=[]
            for k in hist:
                hf=files[k]; wf=prefix/'wrist'/hf.name
                hi=cv2.imread(str(hf));wi=cv2.imread(str(wf))
                head.append(overhead_chw(hi))
                wi=cv2.resize(cv2.copyMakeBorder(wi,80,80,0,0,cv2.BORDER_CONSTANT),(128,128),interpolation=cv2.INTER_AREA)
                wrist.append(wi[:,:,::-1].transpose(2,0,1))
            obs={key:torch.tensor(np.stack(v),device='cuda').float()[None]/255 for key,v in [('overhead',head),('wrist',wrist)]}
            obs['agent_pos']=torch.tensor(q[hist],device='cuda')[None]
            if width is not None:
                obs['agent_pos'][:,:,6]=width
            anchor=obs['agent_pos'][:,-1]
            with torch.inference_mode():
                return model.predict_action(obs,a0=anchor,eps=torch.zeros_like(anchor))['action'][0].cpu().numpy()
        answer=[]
        for ix in [0,j-15,j-7]:
            pred=predict(ix)[-1]
            target=ix+7; delta=(fk(pred)-fk(q[target]))[0]
            cmd_delta=(fk(pred)-fk(cmd[target]))[0]
            answer.append(dict(start=ix,end=target,relative_to_close=target-j,planar_feedback_error_mm=float(np.linalg.norm(delta[:2])),
               signed_feedback_xyz_mm=delta.tolist(),signed_command_xyz_mm=cmd_delta.tolist()))
        times={}
        for name,width in [('recorded',None),('fixed_65p54',65.54)]:
            horizon=min(len(q),j+41)
            widths=[]
            for ix in range(0,horizon,8):
                pred=predict(ix,width)
                widths.extend(pred[:horizon-ix,6].tolist())
            below=np.array(widths)<=55
            hits=np.flatnonzero(below)
            k=int(hits[0]) if len(hits) else None
            triples=np.flatnonzero(below[:-2]&below[1:-1]&below[2:])
            later=np.flatnonzero(~below[k:]) if k is not None else []
            span=(int(later[0]) if len(later) else horizon-k) if k is not None else 0
            times[name]=dict(predicted_close=k,delta_frames=(k-j if k is not None else None),
                 first_run_frames=span,first_run_min_mm=min(widths[k:k+span]) if span else None,
                 first_three_delta=int(triples[0])-j if len(triples) else None,
                 expert_command_mm_at_first=float(cmd[k,6]) if span else None)
        results.append(dict(id=p.name,trained=p.name in training,measured_close=j,windows=answer,
                            fixed8_teacher_forced=times))
    return dict(sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),episodes=results)


if __name__=='__main__':
    w,g,t,o=map(Path,sys.argv[1:5])
    result=evaluate(w,read(g),t,o,Path(sys.argv[5]) if len(sys.argv)>5 else None)
    o.write_text(json.dumps(result,indent=2))
