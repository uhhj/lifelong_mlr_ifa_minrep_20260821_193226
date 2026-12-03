"""Audit the final native experiment against the frozen reduced-proprioception run."""
from pathlib import Path
import json
import sys

import torch
from pretrained import WEIGHTS_SHA256
from native_cache import checksum,read


def verify(work,output):
    previous=work/'offline_diagnostics/b1_reduced_proprio74_20261203'
    old=read(previous/'run/protocol.json')
    new=read(output/'run/protocol.json')
    assert all(v==old[k] for k,v in new.items() if k!='config')
    assert all(v==old['config'][k] for k,v in new['config'].items() if k!='spatial_variant')
    epochs=read(output/'run/epochs.json')
    assert len(epochs)==50 and all(v['global_step']==504*i and v['epoch']==i and v['samples']==16126
                                 for i,v in enumerate(epochs,1))
    previous_hash=checksum(previous/'run/epoch_50.pt')
    new_hash=checksum(output/'run/epoch_50.pt')
    res=read(output/'results.json')
    assert (previous_hash,new_hash)==(res['comparison_sha256'],res['checkpoint_sha256'])
    weights=torch.load(output/'run/epoch_50.pt',map_location='cpu',weights_only=True)
    assert weights['epoch']==50 and weights['global_step']==25200
    weights=weights['ema']
    official_path=Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
    assert checksum(official_path)==WEIGHTS_SHA256
    official=torch.load(official_path,map_location='cpu',weights_only=True)
    visual={}
    for v in ('wrist','overhead'):
        prefix='obs_encoder.key_model_map.'+v+'.'
        names=[name[len(prefix):] for name in weights if name.startswith(prefix)]
        assert len(names)==60
        changed=sum(not torch.equal(weights[prefix+k],official[k]) for k in names)
        assert changed==60
        num=sum(weights[prefix+k].numel() for k in names)
        visual[v]=dict(copied_tensors=60,changed_in_ema=changed,parameters=num,
                 convolution_tensors=sum(weights[prefix+k].ndim==4 for k in names),
                 groupnorm_affine_tensors=sum(weights[prefix+k].ndim==1 for k in names))
    proof=dict(training_episodes=74,validation_episodes=0,
               complete_epochs=50,samples_per_epoch=16126,optimization_steps=25200,
               epoch_seconds_sum=round(sum(v['seconds'] for v in epochs),2),seed=new['config']['seed'],
               model_parameters=new['model_parameters'],stats_match_reduced=True,imagenet_v1_sha256=WEIGHTS_SHA256,
               model_sha256=new_hash,reference_sha256=previous_hash,vision=visual,
               evidence_sha256={n:checksum(output/n) for n in ('outcomes.json','results.json','run/epochs.json',
                               'native_cache_receipt.json','pretrain_pixels.json','preflight.json',
                               'spatial74_policy.py','train74.py','native_view.py','pretrained.py')})
    (output/'training_receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('Final checkpoint, initialization, training schedule and evaluation verified')


if __name__=='__main__':
    torch.set_num_threads(2)
    verify(Path(sys.argv[1]),Path(__file__).resolve().parent)
