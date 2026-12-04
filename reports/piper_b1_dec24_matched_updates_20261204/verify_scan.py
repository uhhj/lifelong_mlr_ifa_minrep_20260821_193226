"""Verify alignment, data membership and the identity of every model in the offline scan."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

from summarize_scan import STEPS, read, summarize


def sha(path):
    with path.open('rb') as stream:
        digest=hashlib.sha256()
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):
            digest.update(chunk)
        return digest.hexdigest()


def verify(root, native):
    manifest=read(root/'training_selection.json')
    ids=manifest['ids']
    episodes=read(native/'ode_cache/metadata.json')['episodes']
    selected=[e for e in episodes if e['id'] in ids]
    assert len(ids)==len(set(ids))==len(selected)==24
    assert all(e['id'].startswith('20261202_') for e in selected) and manifest['validation_episodes']==0
    indices=np.concatenate([np.arange(e['start'],e['stop']) for e in selected])
    assert len(indices)==manifest['samples']==6395
    q=np.load(native/'ode_cache/state.npy',mmap_mode='r')[indices]
    cmd=np.load(native/'ode_cache/command.npy',mmap_mode='r')[indices]
    before=np.load(native/'ode_cache/action.npy',mmap_mode='r')[[e['start'] for e in selected]]
    progress=read(root/'progress.json')
    assert progress['completed'] and progress['step']==25200 and progress['epochs']==126
    base_cfg=read(native/'run/protocol.json')['config']
    results={}
    for step in STEPS:
        cp=root/f'ema_{step:05d}.pt'
        model=torch.load(cp,map_location='cpu',weights_only=True)
        field=read(root/f'field_{step:05d}.json')
        natural=read(root/f'natural_{step:05d}.json')
        summary=summarize(field,natural)
        assert not set(summary['natural']).intersection(ids)
        assert len(model['ema']) and model['step']==step==model['epoch']*200
        assert sha(cp)==summary['sha256']
        cfg=model['config']
        for key in ('batch_size','lr','warmup','seed','flange_tip_mm','history_steps','action_steps'):
            assert cfg[key]==base_cfg[key]
        assert cfg['cosine_schedule_updates']==50400
        assert np.isclose(summary['field_time_s'],2.694220726,rtol=0,atol=1e-9)
        for group,arr in [('agent_pos',q),('action',np.vstack([cmd,before]))]:
            for key,fn in [('min',np.min),('max',np.max),('mean',np.mean),('std',np.std)]:
                assert np.allclose(model['stats'][group][key],fn(arr,axis=0),rtol=1e-6,atol=1e-7)
        results[step]=dict(epoch=model['epoch'],sha256=summary['sha256'],heldout=len(summary['natural']))
        del model
    return dict(selection_sha256=sha(root/'training_selection.json'),count=len(ids),
                samples=len(indices),complete_updates=progress['step'],elapsed_s=progress['elapsed'],
                source_sha256={n:sha(root/n) for n in ['train_verified.py','evaluate_scan.py','adjacent_checkpoints.py']},
                evaluated=results)


if __name__=='__main__':
    root,native,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(verify(root,native),indent=2,allow_nan=False))
