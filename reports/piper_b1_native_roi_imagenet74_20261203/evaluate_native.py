"""Compare native-ROI/ImageNet and reduced-proprioception EMA on the same 16 pairs."""
from decimal import Decimal
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from native_view import overhead_chw


def main(work,folder):
    diag=work/'offline_diagnostics'
    reduced=diag/'b1_reduced_proprio74_20261203'
    sys.path.append(str(reduced))
    from placement_replay import read,policy,summarize,save
    # Preparation and ROI selection have already finished before any scored frames are opened.
    assert read(folder/'pretrain_pixels.json')['all_training_episodes']==74
    old=diag/'b1_vision_contrasts_20261124'
    sys.path.insert(0,str(old))
    from assess import reviewed
    data=torch.load(reduced/'private_placement_inputs.pt',map_location='cpu',weights_only=True)
    cases,pairs=data['cases'],data['pairs']
    assert set(cases)=={ep for pair in pairs for ep in pair}
    assert len(pairs)==16 and len(cases)==32
    assert not set(cases).intersection(read(folder/'coverage.json')['episodes'])
    fixed={(v['recipient'],v['donor'],v['view']):v for v in read(reduced/'outcomes.json')}
    native={}
    for row in reviewed(work,old):
        key=row['episode']
        if key not in cases:continue
        t=row['close']-18
        files=sorted((row['folder']/'episode0/camera/color/overhead').glob('*.jpg'),key=lambda p:Decimal(p.stem))
        begin=row['first']+t-7
        frames=[]
        for n,path in enumerate(files[begin:begin+8]):
            image=cv2.imread(str(path))
            small=cv2.resize(cv2.copyMakeBorder(image,80,80,0,0,cv2.BORDER_CONSTANT),
                             (128,128),interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1)
            assert np.array_equal(small,np.rint(cases[key]['obs']['overhead'][0,n].numpy()*255))
            frames.append(overhead_chw(image))
        assert len(frames)==8
        native[key]=torch.from_numpy(np.stack(frames))[None].float().div(255)
    assert set(native)==set(cases)
    baseline,fk,baseline_hash=policy(reduced,'reduced_spatial')
    candidate,_,new_hash=policy(folder,'native_spatial')
    assert baseline_hash==read(reduced/'results.json')['candidate_sha256']
    rows=[]
    max_deviation=0.
    invariance=0.
    for left,right in pairs:
        for key,other in ((left,right),(right,left)):
            source=cases[key]
            unit=(cases[other]['goal']-source['goal']).numpy()
            unit/=np.linalg.norm(unit)
            anchor=source['previous'].cuda()
            zero=torch.zeros_like(anchor)
            values={}
            for name,m in (('baseline',baseline),('candidate',candidate)):
                def observation(op):
                    incoming=cases[op]['obs']
                    overhead=incoming['overhead'] if name=='baseline' else native[op]
                    return dict(agent_pos=source['obs']['agent_pos'].cuda(),
                                overhead=overhead.cuda(),wrist=incoming['wrist'].cuda())
                def predict(obs):
                    return m.predict_action(obs,a0=anchor,eps=zero)['action']
                def endpoint(plan):
                    return fk(plan[:,-1],m.flange_tip)[0,:2].cpu().numpy().astype(np.float64)
                real=observation(key)
                original=predict(real)
                origin=endpoint(original)
                if name=='candidate':
                    modified=dict(real,agent_pos=real['agent_pos'].clone())
                    modified['agent_pos'][:,:-1]+=1.
                    alt=m.predict_action(modified,a0=anchor-1,eps=zero)['action']
                    invariance=max(invariance,float((original-alt).abs().max()))
                donor=observation(other)
                for view in ('overhead','both'):
                    obs=donor if view=='both' else dict(donor,wrist=real['wrist'])
                    delta=float((endpoint(predict(obs))-origin)@unit)
                    values[name,view]=delta
                    if name=='baseline':
                        max_deviation=max(max_deviation,abs(delta-fixed[key,other,view]['candidate']))
            for view in ('both','overhead'):
                rows.append(dict(pair=[left,right],recipient=key,donor=other,view=view,
                            direction=fixed[key,other,view]['direction'],baseline=values['baseline',view],
                            candidate=values['candidate',view]))
    assert invariance==0 and max_deviation<.02
    result=dict(metrics=summarize(rows),views_in_requested_priority=['both','overhead'],
                training_overlap=0,independent_episodes=32,pairs=16,full_history_native_images=256,
                loaded_steps=25200,checkpoint_sha256=new_hash,comparison_sha256=baseline_hash,
                reduced_replay_max_difference_mm=max_deviation,changed_previous_input_max_difference=invariance,
                deployment=False)
    save(folder/'outcomes.json',rows)
    save(folder/'results.json',result)
    print(result,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():
        main(Path(sys.argv[1]),Path(__file__).resolve().parent)
